"""ЛР4. FP32 проти INT8: одна команда, що виконує пункти 1-5 і записує lab4_results.json.

Основний запуск (з теки Lab 4):
    uv run python run.py --model <lab3_model.pt> --split <split.csv> --data <тека з seg_train і seg_test>

Попередній запуск для прогнозу пункту 4 (лише експорт і діапазони ваг, дані не потрібні):
    uv run python run.py --model <lab3_model.pt> --only-ranges

Будь-яка розбіжність із контрольними числами умови зупиняє роботу (з коментарями про стан).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import report
from common import (
    ARTIFACTS_DIR,
    CLASSES,
    FP32_ONNX,
    INPUT_NAME,
    INT8_ONNX,
    INT8_PER_TENSOR_ONNX,
    MEAN,
    PREP_ONNX,
    QUALITY_BATCH,
    REPORTS_DIR,
    RESULTS_JSON,
    STD,
    THREADS,
    ControlError,
    env_info,
    file_mb,
    git_info,
    load_model,
    make_session,
    onnx_logits,
    require,
    sha256_file,
    write_json,
)
from data import (
    calibration_control,
    calibration_rows,
    labels_of,
    load_images,
    part_rows,
    read_split,
    split_control,
)
from export_check import check_export, export_fp32, export_settings
from latency import measure, protocol
from latency import summarize as summarize_latency
from quality import quality_row, se_single_model
from quantize import pre_process, quantization_settings, quantize
from weight_ranges import conv_weight_ranges
from weight_ranges import summarize as summarize_ranges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ЛР4: FP32 проти INT8 (ONNX Runtime, CPU)")
    parser.add_argument("--model", type=Path, required=True, help="lab3_model.pt з ЛР3")
    parser.add_argument("--split", type=Path, help="split.csv з ЛР3")
    parser.add_argument("--data", type=Path, help="тека, у якій лежать seg_train і seg_test")
    parser.add_argument("--only-ranges", action="store_true",
                        help="лише експорт і діапазони ваг згорток (для прогнозу пункту 4)")
    args = parser.parse_args()
    if not args.only_ranges and (args.split is None or args.data is None):
        parser.error("для основного запуску потрібні --split і --data")
    return args


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def require_all(controls: dict, what: str) -> None:
    failed = [k for k, ok in controls.items() if not ok]
    require(not failed, f"{what}: не виконано контроль {failed}.")


def only_ranges(args: argparse.Namespace) -> None:
    """Експорт і таблиця r - до запуску досліду, щоб записати прогноз у README."""
    model, meta = load_model(args.model)
    fp32 = ARTIFACTS_DIR / FP32_ONNX
    export_fp32(model, fp32, meta["img_size"])
    rows = conv_weight_ranges(fp32)
    text = report.ranges_markdown(rows, summarize_ranges(rows))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "weight_ranges.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Збережено в {REPORTS_DIR / 'weight_ranges.md'}. Запишіть прогноз пункту 4 у README "
          "і закомітьте його до основного запуску.")


def main_run(args: argparse.Namespace) -> None:
    t_total = time.perf_counter()
    timings: dict[str, float] = {}
    paths = {name: ARTIFACTS_DIR / name
             for name in (FP32_ONNX, PREP_ONNX, INT8_ONNX, INT8_PER_TENSOR_ONNX)}

    # ------------------------------------------------------------ модель і поділ
    model, meta = load_model(args.model)
    img_size = meta["img_size"]
    rows = read_split(args.split)
    split = split_control(rows)
    log(f"Поділ: train {split['train']['count']} / {split['train']['name_sum']}, "
        f"test {split['test']['count']} / {split['test']['name_sum']}")
    require(all(s["matches"] for s in split.values()),
            "Поділ не збігається з рядком «Разом» ЛР3: виправте split.csv у ЛР3.")

    test_rows = part_rows(rows, "test")
    labels = labels_of(test_rows)
    log(f"Завантаження {len(test_rows)} зображень test...")
    start = time.perf_counter()
    x_test = load_images(args.data, test_rows, img_size)
    timings["load_test_images"] = time.perf_counter() - start

    # ------------------------------------------------------------ 1. експорт і перевірка
    log("1. Експорт у ONNX і перевірка відповідності...")
    timings["export"] = export_fp32(model, paths[FP32_ONNX], img_size)
    export, z_fp32 = check_export(model, paths[FP32_ONNX], x_test, labels)
    log(f"   max|Δz| = {export['max_abs_logit_diff']:.3e}, збіг класів "
        f"{export['argmax_agreement']:.4f}, macro-F1 {export['macro_f1_onnx_fp32']:.4f}, "
        f"Conv {export['conv_nodes']}, BN {export['batchnorm_nodes']}")
    require_all(export["controls"], "Перевірка експорту")
    pred_fp32 = z_fp32.argmax(axis=1)

    # ------------------------------------------------------------ 2. калібрування й квантизація
    calib = calibration_rows(rows)
    calibration = calibration_control(calib)
    log(f"2. Калібрувальна вибірка: {calibration['count']} зображень, сума імен "
        f"{calibration['name_sum']}, за класами {calibration['per_class']}")
    require(calibration["matches"], "Калібрувальна вибірка не збігається з контролем умови.")
    start = time.perf_counter()
    x_calib = load_images(args.data, calib, img_size)
    timings["load_calibration_images"] = time.perf_counter() - start
    log("   quant_pre_process і quantize_static (per-channel)...")
    timings["pre_process"] = pre_process(paths[FP32_ONNX], paths[PREP_ONNX])
    timings["quantize_int8"] = quantize(paths[PREP_ONNX], paths[INT8_ONNX], x_calib,
                                        per_channel=True)

    # ------------------------------------------------------------ 3. якість
    log("3. Якість INT8 на test...")
    pred_int8 = onnx_logits(make_session(paths[INT8_ONNX]), x_test).argmax(axis=1)
    quality = {"n": len(labels),
               "fp32": quality_row(labels, pred_fp32, pred_fp32),
               "int8": quality_row(labels, pred_int8, pred_fp32)}

    # ------------------------------------------------------------ 4. потензорні ваги
    log("4. Діапазони ваг і модель per-tensor...")
    ranges = conv_weight_ranges(paths[FP32_ONNX])
    timings["quantize_int8_per_tensor"] = quantize(paths[PREP_ONNX], paths[INT8_PER_TENSOR_ONNX],
                                                   x_calib, per_channel=False)
    pred_pt = onnx_logits(make_session(paths[INT8_PER_TENSOR_ONNX]), x_test).argmax(axis=1)
    quality["int8_per_tensor"] = quality_row(labels, pred_pt, pred_fp32)
    se_single = se_single_model(quality["fp32"]["accuracy"], len(labels))
    se_paired = quality["int8"]["se_delta_acc"]
    quality["se_single_model_fp32"] = se_single
    quality["se_ratio_single_to_paired_int8"] = se_single / se_paired if se_paired > 0 else None
    for v in ("int8", "int8_per_tensor"):
        q = quality[v]
        log(f"   {v}: macro-F1 {q['macro_f1']:.4f}, згода {q['agreement_with_fp32']:.4f}, "
            f"b = {q['b']}, c = {q['c']}, відрізняється від шуму: {q['differs_from_noise']}")

    # ------------------------------------------------------------ 5. затримка
    log("5. Затримка (3 раунди × (20 + 100) викликів на варіант)...")
    sessions = {"fp32": make_session(paths[FP32_ONNX]), "int8": make_session(paths[INT8_ONNX])}
    x_latency = np.ascontiguousarray(x_test[:1])           # перше зображення test, 1 x 3 x s x s
    latency = summarize_latency(measure(sessions, x_latency))
    log(f"   p50 FP32 {latency['fp32']['p50_ms']:.2f} мс, INT8 {latency['int8']['p50_ms']:.2f} мс, "
        f"прискорення {latency['speedup_p50']:.2f}, виміряна зміна: {latency['change_measured']}")

    # ------------------------------------------------------------ запис
    files = {"fp32": paths[FP32_ONNX], "int8": paths[INT8_ONNX],
             "int8_per_tensor": paths[INT8_PER_TENSOR_ONNX]}
    timings["total"] = time.perf_counter() - t_total
    results = {
        "lab": "ЛР4. FP32 проти INT8",
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join(["uv run python", *sys.argv]),
        "inputs": {
            "model": {"path": str(args.model), "sha256": sha256_file(args.model), **meta},
            "split": {"path": str(args.split), "sha256": sha256_file(args.split)},
            "data_root": str(args.data),
        },
        "git": git_info(),
        "environment": env_info(),
        "settings": {
            "transform": [f"Resize(({img_size}, {img_size}))", "ToTensor()",
                          f"Normalize(mean={MEAN}, std={STD})"],
            "image_loading": "PIL.Image.open(...).convert('RGB')",
            "export": export_settings(),
            "quantization": quantization_settings(per_channel=True),
            "per_tensor_experiment": quantization_settings(per_channel=False),
            "session": {"providers": ["CPUExecutionProvider"], "intra_op_num_threads": THREADS,
                        "inter_op_num_threads": THREADS,
                        "graph_optimization_level": "default"},
            "quality": {"part": "test", "batch_size": QUALITY_BATCH, "order": "split.csv"},
            "latency": {**protocol(), "batch_size": 1,
                        "input": f"first test image in split.csv order ({test_rows[0]['file']}), "
                                 f"float32, shape {list(x_latency.shape)}, feed name {INPUT_NAME}"},
        },
        "split_control": split,
        "export_check": export,
        "calibration": calibration,
        "timings_s": timings,
        "files": {v: {"name": p.name, "bytes": p.stat().st_size, "mb": file_mb(p)}
                  for v, p in files.items()},
        "quality": quality,
        "weight_ranges": {**summarize_ranges(ranges), "convs": ranges},
        "latency": latency,
    }
    write_json(RESULTS_JSON, results)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "results.md").write_text(report.results_markdown(results), encoding="utf-8")
    write_predictions(REPORTS_DIR / "test_predictions.csv", test_rows,
                      {"fp32": pred_fp32, "int8": pred_int8, "int8_per_tensor": pred_pt})
    log(f"Готово за {timings['total']:.0f} с: {RESULTS_JSON.name}, reports/results.md, "
        "reports/test_predictions.csv")


def write_predictions(path: Path, rows: list[dict], preds: dict[str, np.ndarray]) -> None:
    """Передбачення трьох варіантів для кожного зображення test (для перевірки b і c)."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file", "label", *preds])
        for i, r in enumerate(rows):
            writer.writerow([r["file"], r["label"], *(CLASSES[p[i]] for p in preds.values())])


def main() -> None:
    args = parse_args()
    try:
        if args.only_ranges:
            only_ranges(args)
        else:
            main_run(args)
    except ControlError as e:
        print(f"\nПОМИЛКА КОНТРОЛЮ: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
