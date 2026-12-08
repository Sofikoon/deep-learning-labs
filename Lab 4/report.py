"""Таблиці для README з lab4_results.json: reports/results.md і reports/weight_ranges.md.

Числа беруться лише з результатів запуску, тож таблиці README збігаються з lab4_results.json.
"""

from __future__ import annotations

from common import CLASSES

_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_VARIANTS = {"fp32": "FP32", "int8": "INT8", "int8_per_tensor": "INT8 per-tensor (пункт 4)"}


def num(x: float, digits: int = 4) -> str:
    """0.8968 -> «0,8968» (десяткова кома)."""
    return f"{x:.{digits}f}".replace(".", ",")


def signed(x: float, digits: int = 4) -> str:
    return ("+" if x >= 0 else "−") + num(abs(x), digits)


def integer(n: int) -> str:
    """11993084 -> «11 993 084»."""
    return f"{n:,}".replace(",", " ")


def sci(x: float, digits: int = 2) -> str:
    """5.25e-05 -> «5,25 · 10⁻⁵»."""
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return f"{mantissa.replace('.', ',')} · 10{str(int(exponent)).translate(_SUPERSCRIPT)}"


def yes(flag: bool) -> str:
    return "так" if flag else "ні"


def row(*cells: object) -> str:
    """Рядок markdown-таблиці."""
    return "| " + " | ".join(str(c) for c in cells) + " |"


def header(*names: str) -> list[str]:
    return [row(*names), "|" + "---|" * len(names)]


# ================================================================== пункт 4: діапазони ваг
def ranges_markdown(rows: list[dict], summary: dict, level: int = 2) -> str:
    lines = [f"{'#' * level} Діапазони каналів ваг згорток (lab4_fp32.onnx)", ""]
    lines += header("Згортка", "Форма ваг", "max α_c", "median α_c", "r", "log₂ r, біта")
    for d in rows:
        shape = " × ".join(str(s) for s in d["shape"])
        lines.append(row(f"`{d['node']}`", shape, num(d["alpha_max"]), num(d["alpha_median"]),
                         num(d["r"], 2), num(d["log2_r"], 2)))
    top = "; ".join(f"`{d['node']}` - {num(d['r'], 2)}" for d in summary["top3"])
    median = (f"Медіана r за {summary['conv_count']} згортками: {num(summary['median_r'], 2)}, "
              f"тобто медіанному каналу потензорний крок коштує "
              f"log₂ r = {num(summary['log2_median_r'], 2)} біта.")
    lines += ["", f"Три згортки з найбільшим r: {top}.", median, ""]
    return "\n".join(lines)


# ================================================================== пункт 3: якість
def quality_table(quality: dict, variants: list[str]) -> list[str]:
    lines = header("Варіант", "macro-F1", "accuracy", "Згода з FP32", "b", "c", "Δacc ± SE",
                   "\\|b − c\\|", "2√(b + c)", "Відрізняється від шуму")
    for v in variants:
        q = quality[v]
        if v == "fp32":
            lines.append(row(_VARIANTS[v], num(q["macro_f1"]), num(q["accuracy"]), 1, 0, 0,
                             "-", "-", "-", "-"))
            continue
        verdict = yes(q["differs_from_noise"])
        if q["direction"]:
            verdict += ", краща" if q["direction"] == "better" else ", гірша"
        lines.append(row(_VARIANTS[v], num(q["macro_f1"]), num(q["accuracy"]),
                         num(q["agreement_with_fp32"]), q["b"], q["c"],
                         f"{signed(q['delta_acc'])} ± {num(q['se_delta_acc'])}",
                         q["abs_b_minus_c"], num(q["two_sqrt_b_plus_c"], 2), verdict))
    return lines


# ================================================================== увесь звіт
def results_markdown(res: dict) -> str:
    split, exp, cal = res["split_control"], res["export_check"], res["calibration"]
    quality, ranges, lat = res["quality"], res["weight_ranges"], res["latency"]
    files, timings, env, git = res["files"], res["timings_s"], res["environment"], res["git"]

    out = ["# ЛР4: результати запуску", "",
           f"Команда: `{res['command']}`", "",
           (f"Commit: `{git.get('commit')}`, незакомічені зміни в коді: "
            f"{git.get('uncommitted_code_changes')}"), ""]

    out += ["## Контроль поділу", ""]
    out += header("Частина", "Кількість", "Сума імен", "Збігається з умовою")
    for part in ("train", "test"):
        s = split[part]
        out.append(row(part, s["count"], integer(s["name_sum"]), yes(s["matches"])))

    out += ["", "## 1. Експорт і перевірка відповідності", ""]
    out += header("Величина", "Значення")
    out += [row("max \\|z_ONNX − z_PyTorch\\|", sci(exp["max_abs_logit_diff"])),
            row("Збіг передбаченого класу", num(exp["argmax_agreement"])),
            row("macro-F1 PyTorch", num(exp["macro_f1_pytorch"])),
            row("macro-F1 ONNX FP32", num(exp["macro_f1_onnx_fp32"])),
            row("Вузлів Conv / BatchNormalization",
                f"{exp['conv_nodes']} / {exp['batchnorm_nodes']}"),
            row("Файл lab4_fp32.onnx",
                f"{integer(exp['fp32_file_bytes'])} байт = {num(exp['fp32_file_mb'], 2)} МБ"),
            ""]

    out += ["## 2. Калібрування й квантизація", "",
            (f"Калібрувальна вибірка: {cal['count']} зображень, "
             f"сума імен {integer(cal['name_sum'])}, збігається з умовою: {yes(cal['matches'])}."),
            ""]
    out += header(*CLASSES)
    out += [row(*(cal["per_class"][c] for c in CLASSES)), ""]
    out += header("Етап", "Час, с")
    out += [row("Експорт у ONNX", num(timings["export"], 2)),
            row("quant_pre_process", num(timings["pre_process"], 2)),
            row("quantize_static, per-channel (калібрування + квантизація)",
                num(timings["quantize_int8"], 2)),
            row("quantize_static, per-tensor (пункт 4)", num(timings["quantize_int8_per_tensor"], 2)),
            row("Завантаження 200 калібрувальних зображень",
                num(timings["load_calibration_images"], 2)),
            ""]

    out += [f"## 3. Якість (test, n = {quality['n']})", ""]
    out += quality_table(quality, ["fp32", "int8"])
    ratio = quality["se_ratio_single_to_paired_int8"]
    se_text = (f"SE частки правильних відповідей однієї моделі (FP32): √(p(1 − p)/n) = "
               f"{num(quality['se_single_model_fp32'])}; парна SE(Δacc) для INT8 - "
               f"{num(quality['int8']['se_delta_acc'])}")
    se_text += f", менша в {num(ratio, 1)} раза." if ratio is not None else "."
    out += ["", se_text, ""]

    out += ["## 4. Дослід із потензорними вагами", "",
            ranges_markdown(ranges["convs"], ranges, level=3),
            "### Рядок таблиці пункту 3 для per-tensor", ""]
    out += quality_table(quality, ["fp32", "int8", "int8_per_tensor"])

    out += ["", "## 5. Затримка (B = 1, 1 потік)", ""]
    out += header("Варіант", "Файл, МБ", "p50, мс", "p95, мс", "p50 за раундами, мс")
    for v in ("fp32", "int8"):
        rounds = " / ".join(num(x, 2) for x in lat[v]["p50_rounds_ms"])
        out.append(row(_VARIANTS[v], num(files[v]["mb"], 2), num(lat[v]["p50_ms"], 2),
                       num(lat[v]["p95_ms"], 2), rounds))
    size_ratio = files["fp32"]["mb"] / files["int8"]["mb"]
    verdict = "виміряна" if lat["change_measured"] else "не виміряна"
    out += ["",
            (f"Прискорення p50_FP32 / p50_INT8 = {num(lat['speedup_p50'], 2)}; "
             f"відношення p95 = {num(lat['ratio_p95'], 2)}; "
             f"зменшення файлу в {num(size_ratio, 2)} раза."),
            (f"Відрізки p50 за раундами перетинаються: {yes(lat['intervals_overlap'])} → "
             f"зміна затримки {verdict}."),
            ""]

    out += ["## Середовище", ""]
    out += header("Параметр", "Значення")
    out += [row("Процесор", env["cpu"]),
            row("Логічних ядер", env["cpu_logical_cores"]),
            row("Розширення CPU, які бачить PyTorch", env["torch_cpu_capability"]),
            row("ОС", env["os"]),
            row("Python", env["python"]),
            row("PyTorch", env["torch"]),
            row("ONNX", env["onnx"]),
            row("ONNX Runtime", env["onnxruntime"]),
            row("Потоків (intra / inter)",
                f"{env['intra_op_num_threads']} / {env['inter_op_num_threads']}"),
            row("Розмір пакета при вимірюванні затримки", env["latency_batch_size"]),
            ""]
    return "\n".join(out)
