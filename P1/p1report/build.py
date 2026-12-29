"""Create an offline, self-contained report from the independently checked summaries."""

from __future__ import annotations
import json, sys, argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p1"))
from check_push import A8, SIX, SEEDS, read, digest, verify
from metrics import OUT, stats, outcome_condition, np, SOURCES
from show_push import verify_media


def source(name):
    return (HERE / name).read_text()


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")


def card(title, big, caption, unit=""):
    return f'<article><h3>{title}</h3><span class="big">{big}<i>{unit}</i></span><small>{caption}</small></article>'


def deck(*cards):
    return '<div class="cards">' + "".join(cards) + "</div>"


def per_seed(data, scenarios, seeds):
    out = {}
    for s in seeds:
        a = out[str(s)] = {}
        for t in SIX:
            y = outcome_condition(data, [s], t)
            labels = scenarios[SOURCES[t][0]]["cluster"]
            a[t] = stats(y, labels, [s])
    return out


def bundle(preview):
    summary = read(OUT / "statistics.json")
    seeds = summary["seeds"]
    assert seeds == ([3072] if preview else SEEDS)
    scene, _ = verify.protocol(A8)
    with np.load(OUT / "first.npz") as f:
        data = dict(f)
    per = per_seed(data, scene, seeds)
    conditions = summary["conditions"]
    raw = read(OUT / "push.json")
    response = read(OUT / "response.json")
    for s in seeds:
        for t in SIX:
            st = per[str(s)][t]
            assert st["n"] == (600 if t in ("standard", "short", "elbow") else 1818)
            for g in ("B", "D", "BD", "DB", "BD_lin", "DB_lin") + (
                () if preview else ("frozen_B", "frozen_D")
            ):
                assert st["rates"][g]["hits"][0] == conditions[t]["rates"][g]["hits"][seeds.index(s)]
                assert np.isclose(
                    st["rates"][g]["mean"], conditions[t]["rates"][g]["by_seed"][seeds.index(s)]
                )
            if t == "novel":
                for label in ["BD", "DB"]:
                    assert (
                        st["effects"][label + "-native"]["mean"] < -10
                        or st["rates"][label]["mean"] < 0.5 * st["rates"][label[1]]["mean"]
                    )
    assert raw["totals"]["prediction_calls"] == 0 and raw["totals"]["max_replay_error"] <= 1e-7
    return dict(
        **summary,
        perSeed=per,
        response=response,
        totals=raw["totals"],
        first=read(OUT / "first_command.json"),
    )


def initial(payload):
    assert payload["seeds"] == [3072]
    first = payload["conditions"]["novel"]
    v = first["rates"]

    def rate(g):
        return f"{v[g]['mean']:.2f}%"

    def row(g):
        return card(
            g[0] + "/" + g[1] + " 线性对齐", rate(g + "_lin"), "直换 " + rate(g) + "　原配 " + rate(g[1])
        )

    landing = deck(
        card(
            "原配 D/D 较 B/B",
            f"+{first['effects']['D-B']['mean']:.2f}",
            "留出起点，每组 1,818 次",
            "个百分点",
        ),
        row("BD"),
        row("DB"),
    )
    return dict(
        TITLE="INTACT · 视觉编码器与控制器互换 | 3072 阶段记录",
        STAGE="阶段记录　/　3072",
        KICKER="PushT　·　B 与 D 双向交换　/　单个训练种子",
        HEADING="对齐视觉特征后，控制能恢复多少？",
        SUMMARY="在留出起点上，直接交换后两组成功率都低于 4%。只用训练图像拟合线性映射后，两组都恢复到约 25%。这说明原模型的视觉输出和控制器之间存在接口差异。单靠交换结果，还无法判断哪一套视觉表征更易复用。",
        LANDING=landing,
    )


def protocol(db):
    q = db["totals"]
    run_note = ""
    if (
        "factorial" in db["conditions"]["novel"]
        and len(db["seeds"]) == 3
        and (OUT.parent / "runtime/restart-3073A.json").is_file()
    ):
        from restart_check import verify as verify_replacement

        verify_replacement()
        run_note = (
            "<p>3073 A 第一次运行在记录 1,100 步后因进程段错误中断，原因未确认。已用相同设置从头训练 5,623 步。"
            "初始化、数据顺序、首批次和首次损失完全匹配，未使用确定性训练，后续损失有差异。"
            "只计入完整重跑的结果，中断前的部分训练已排除。</p>"
        )
    return f"""<section id="protocol">
    <div class="cap">%%ORDER%%　/　如何复核</div>
    <h2>同起点、同目标、同一台桌面机</h2>
    <p>B 和 D 都使用 Local、Goal 和 SIGReg。D 额外使用 Forward，均不开启 SADL。E 在 D 的基础上加 SADL。每次只执行一个动作块，每 5 个原始动作重新读图。推理时删除预测器和预测投影，禁止从共享网络进入预测路径。交换时逐个模块核对权重和缓冲区，核对每轮当前图与目标图两次调用。</p>
    <div class="two">
    <article class="panel"><h3>留出起点、清空历史、远目标</h3><p class="mini">留出 18 个完整的初始姿态组，每组 101 个案例，共 1,818 次。主条件从示范中途起步，开始时提供前 5 步示范动作，目标是示范 25 步后的图像。清空历史只把起始历史清零。远目标保留历史，目标换成 50 步后。第一块之后只用模型自己的动作历史。</p></article>
    <article class="panel"><h3>标准 T、短 T、L 形</h3><p class="mini">三套形状共享 600 个起点。起始无接触，历史为零。每个目标均由 25 步可达动作轨迹生成，条件间保持同一套固定案例。模型只收到目标图，不接收生成目标的动作序列。这是形状变化测试，不能推及未见的任务。</p></article>
    </div>
    <details open><summary>成功标准和误差范围</summary>
    <p>最多执行 50 步。从第 1 步起，在每个原始动作之后检查。推杆与物块的四维位置向量到目标的欧氏距离小于 20 像素，且周期归一后的物块角度误差小于 20°，即记成功。表中为回合成功率，差值为百分点。配对区间用相同场景整组重采样 20,000 次，取 2.5% 和 97.5% 分位数。固定训练种子，反映场景抽样变化。</p>
    <p>本页对应的 PushT 记录覆盖 {q["tests"]:,} 组条件，共 {q["trials"]:,} 个回合。CPU 逐步重放 {q["actions"]:,} 个原始动作，最大状态偏差 {q["max_replay_error"]:.2g}，推理预测路径调用 {q["prediction_calls"]} 次。3072 是上一轮训练的权重。本页重新在 RTX 4070 Ti SUPER 上评测，计算精度差异会在闭环内累积，上一轮云端结果保留在原报告中。</p>
    {run_note}
    </details>
    <p class="mini">实现来自 <a href="https://github.com/zju3dv/SADL/tree/193a50621ddfc47a5a5f07c5a93c700b2b22fefc">SADL 公开代码</a>。PushT 训练参数 8,961,346，部署保留 8,131,522 个参数。结论只覆盖该实现和评测设置，尚未验证 INTACT-Zero 的 18M 版本。</p>
    </section>"""


def generate(db, out, preview, movies):
    sections = []
    styles = ["site.css"]
    scripts = []

    def add(fragment, name, anchor, js=None):
        no = f"{len(sections) + 1:02}"
        sections.append((fragment.replace("%%ORDER%%", no), name, anchor))
        if js:
            scripts.append(js)

    if preview:
        text = initial(db)
    else:
        import findings

        text = findings.opening(db)
        if db.get("paired_stage"):
            text["STAGE"] = "三种子 · 交换与重训"
            text["SUMMARY"] += (
                " 本版已包含三种子的 B、D、E 和冻结重训，完整八组交互分析将在其余训练结束后补入。"
            )
        findings.before(db, add, styles)
    transfer = source("transfer.html")
    if not preview:
        transfer = transfer.replace("</section>", findings.ridge_check(db) + "</section>")
    add(transfer, "交换", "exchange", "transfer.js")
    add(source("viewer.html"), "回放", "viewer", "viewer.js")
    if not preview:
        findings.after(db, add, styles)
    add(protocol(db), "方法", "protocol")
    text.update(
        CSS="\n".join(map(source, styles)),
        SCRIPTS="\n".join(map(source, scripts)),
        BODY="\n".join(x for x, _, _ in sections),
        NAV="".join(f'<a href="#{tag}">{label}</a>' for _, label, tag in sections),
        PAYLOAD=compact(db),
        MOVIES=compact(movies),
    )
    doc = source("index.html")
    for key, value in text.items():
        token = f"%%{key}%%"
        assert token in doc, token
        doc = doc.replace(token, value)
    assert "%%" not in doc and "<script src" not in doc
    out.parent.mkdir(exist_ok=True, parents=True)
    temp = out.with_suffix(".tmp")
    temp.write_text(doc)
    temp.replace(out)
    print(out, out.stat().st_size, digest(out), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--decode", action="store_true")
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Report verified B/D/E, exchange and refit before every factorial cell has finished.",
    )
    a = parser.parse_args()
    assert not (a.paired and a.preview)
    data = bundle(a.preview)
    if a.paired:
        assert all(
            {"B", "D", "frozen_B", "frozen_D", "BD", "DB", "BD_lin", "DB_lin"}.issubset(
                data["conditions"][k]["rates"]
            )
            for k in SIX
        )
        assert {"E", "frozen_h_B", "frozen_h_D"}.issubset(data["conditions"]["novel"]["rates"])
        data["paired_stage"] = True
    movies = {str(s): verify_media(s, a.preview, a.decode) for s in data["seeds"]}
    generate(data, a.out, a.preview, movies)


if __name__ == "__main__":
    main()
