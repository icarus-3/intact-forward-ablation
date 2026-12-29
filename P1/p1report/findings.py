"""Tables and model comparisons. All numeric text is computed from verified artifacts."""

from pathlib import Path
from check_push import SIX, digest

HERE = Path(__file__).resolve().parent
TESTS = dict(novel="留出起点", cold="清空历史", standard="标准 T", short="短 T", elbow="L 形", far="远目标")
ITEMS = ["F", "L", "S", "FL", "FS", "LS", "FLS"]
LABELS = dict(F="Forward", L="Local", S="SADL")
CONTROLS = dict(
    B="B/B",
    D="D/D",
    E="E/E",
    BD="B/D",
    DB="D/B",
    BD_lin="B/D 对齐",
    DB_lin="D/B 对齐",
    frozen_B="冻结 B",
    frozen_D="冻结 D",
)


def source(key):
    return (HERE / key).read_text()


def label(key):
    return " × ".join(LABELS[k] for k in key)


def f(x, n=2):
    return f"{x:.{n}f}".replace("-", "−")


def signed(x, n=2):
    y = 0.0 if abs(x) < 0.5 * 10**-n else x
    return ("+" if y > 0 else "") + f(y, n)


def per(x):
    return f(x) + "%"


def measure(row, key="mean", n=2):
    return signed(row[key], n)


def band(v, n=2, start="lo", end="hi"):
    return f"{signed(v[start], n)} 至 {signed(v[end], n)}"


def cut(x):
    return f"{x['positive_groups']} 正、{x['negative_groups']} 负"


def table(names, rows, title="", note="", emph=()):
    cap = f"<caption>{title}<span>{note}</span></caption>" if title else ""
    thead = "<thead><tr>" + "".join('<th scope="col">' + k + "</th>" for k in names) + "</tr></thead>"
    body = []
    for j, r in enumerate(rows):
        assert len(names) == len(r), (names, r)
        cls = ' class="active"' if j in emph else ""
        body.append(
            f'<tr{cls}><th scope="row">{r[0]}</th>' + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>"
        )
    return (
        '<div class="scroll reporttbl"><table class="gridtbl">'
        + cap
        + thead
        + "<tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def compact(row, n=2):
    return "、".join(signed(x, n) for x in row["by_seed"])


def bar(v, key, name, left=-35, right=60):
    x = v[key]

    def at(k):
        return 100 * (k - left) / (right - left)

    assert left <= x["lo"] <= x["mean"] <= x["hi"] <= right
    return (
        f'<div class="effect"><span>{name}</span><div class="scale">'
        + f'<i style="left:{at(0):.3f}%"></i><b style="left:{at(x["lo"]):.3f}%;width:{at(x["hi"]) - at(x["lo"]):.3f}%"></b>'
        + f'<em style="left:{at(x["mean"]):.3f}%"></em></div><strong>{signed(x["mean"])}</strong>'
        + f"<small>{band(x, 1)}</small></div>"
    )


def chart(rows):
    import math

    lo = 10 * math.floor((min([0] + [q[k]["lo"] for q, k, _ in rows]) - 3) / 10)
    hi = 10 * math.ceil((max([0] + [q[k]["hi"] for q, k, _ in rows]) + 3) / 10)
    hdr = (
        f'<div class="effect head"><span>成对对照</span><div class="ends">'
        f'<span>{f(lo, 0)}</span><span style="left:{100 * (-lo) / (hi - lo):.3f}%">0</span><span>{signed(hi, 0)}</span></div>'
        "<strong>差值</strong><small>95% 场景区间</small></div>"
    )
    return (
        '<div class="panel chart">'
        + hdr
        + "".join(bar(q, k, title, lo, hi) for q, k, title in rows)
        + "</div>"
    )


def seeds_panel(db, caption):
    t = db["conditions"]
    v = t["novel"]
    z = v["effects"]
    scores = v["rates"]
    rows = []
    for j, s in enumerate(db["seeds"]):
        row = [str(s)]
        for g in "BDE":
            n = scores[g]["hits"][j]
            row.append(per(100 * n / v["n"]) + f" <small>({n:,})</small>")
        for k in ["D-B", "E-D"]:
            row.append(signed(z[k]["by_seed"][j]))
        rows.append(row)
    rows.append(
        [
            "三种子均值",
            *[per(scores[g]["mean"]) for g in "BDE"],
            signed(z["D-B"]["mean"]),
            signed(z["E-D"]["mean"]),
        ]
    )
    p = table(
        ["训练种子", "B", "D", "E", "D − B", "E − D"],
        rows,
        "留出起点",
        "每行每组 1,818 回合，括号内为成功次数。差值为百分点。",
        [len(rows) - 1],
    )
    q = chart(
        [
            (t[g]["effects"], c, TESTS[g] + " · " + ("D − B" if c == "D-B" else "E − D"))
            for c in ("D-B", "E-D")
            for g in ("novel", "cold", "far")
        ]
    )
    changes = table(
        ["条件", "B", "D", "E", "D − B", "E − D"],
        [
            [
                TESTS[k],
                *[per(t[k]["rates"][g]["mean"]) for g in "BDE"],
                *[signed(t[k]["effects"][c]["mean"]) for c in ("D-B", "E-D")],
            ]
            for k in ("novel", "cold", "far")
        ],
    )
    extra = []
    for k, label in [("D-B", "Forward"), ("E-D", "SADL")]:
        d = z[k]
        if "omit_min" in d:
            extra.append(
                f"去掉任一个训练种子，{label} 的其余两种子平均差为 {band(d, 2, 'omit_min', 'omit_max')} 个百分点。"
            )
    rows = []
    for key, title in [
        ("novel", "全部"),
        ("novel_motion", "需推动或转动"),
        ("novel_not_near", "排除近似图对"),
        ("novel_motion_not_near", "两项同时满足"),
    ]:
        r = t[key]
        rows.append(
            [
                title,
                f"{r['n']:,}",
                *[per(r["rates"][g]["mean"]) for g in "BDE"],
                *[signed(r["effects"][k]["mean"]) for k in ("D-B", "E-D")],
            ]
        )
    subset = table(["子集", "每种子回合", "B", "D", "E", "D − B", "E − D"], rows)
    return f"""<section id="robust"><div class="cap">%%ORDER%%　/　重复训练</div>
    <h2>Forward 和 SADL 分别带来多少变化</h2>
    <p>三组都保留 Local、Goal 与 SIGReg。B 与 D 只差 Forward，D 与 E 只差 SADL。同一行共用初始化和训练窗口次序，对照时使用同一批起点。</p>
    {p}
    <p class="mini">{"".join(extra)}这些范围描述三次训练的波动。下图的区间只反映测试场景变化。</p>
    {q}
    <p>{caption}</p>
    <details><summary>查看清空历史、远目标与排除近似样本的结果</summary>
    {changes}<p>主评测包括只需要移动推杆即可接近目标的场景。为使物块必须移动，额外要求物块中心与目标相差至少 20 像素或相差至少 20°。另按上一轮的位姿邻近规则排除与训练集起终点都很接近的图对。</p>{subset}
    <p>这些是同一留出集的敏感性检查。主终点始终为完整留出起点成功率。</p>
    </details>{feedback(db)}</section>"""


def frozen_panel(db, caption):
    t = db["conditions"]
    v = t["novel"]
    r = v["rates"]
    e = v["effects"]
    rows = []
    for j, s in enumerate(db["seeds"]):
        values = [r[g]["by_seed"][j] for g in ("frozen_B", "frozen_D")]
        rows.append(
            [
                str(s),
                *[per(a) for a in values],
                *[signed(e[k]["by_seed"][j]) for k in ("frozen_D-B", "D-B", "frozen_change")],
            ]
        )
    rows.append(
        [
            "三种子均值",
            *[per(r[g]["mean"]) for g in ("frozen_B", "frozen_D")],
            *[signed(e[k]["mean"]) for k in ("frozen_D-B", "D-B", "frozen_change")],
        ]
    )
    main = table(
        ["训练种子", "冻结 B", "冻结 D", "重训 D − B", "原配 D − B", "差距变化"],
        rows,
        "新 Actor 训练后",
        "主条件，差值为百分点",
        [len(rows) - 1],
    )
    extra = table(
        ["条件", "重训 B", "重训 D", "重训差", "原配差", "差距变化", "变化的 95% 区间"],
        [
            [
                TESTS[k],
                *[per(t[k]["rates"][g]["mean"]) for g in ("frozen_B", "frozen_D")],
                *[signed(t[k]["effects"][c]["mean"]) for c in ("frozen_D-B", "D-B", "frozen_change")],
                band(t[k]["effects"]["frozen_change"], 1),
            ]
            for k in SIX
        ],
    )
    h = table(
        ["训练方案", "B 来源", "D 来源", "D − B", "95% 场景区间"],
        [
            [
                tag,
                per(r[prefix + "B"]["mean"]),
                per(r[prefix + "D"]["mean"]),
                signed(e[key]["mean"]),
                band(e[key], 1),
            ]
            for tag, prefix, key in [
                ("联合训练", "", "D-B"),
                ("冻结 ViT 和投影层", "frozen_", "frozen_D-B"),
                ("只冻结 ViT", "frozen_h_", "h_D-B"),
            ]
        ],
    )
    return f"""<section id="freeze"><div class="cap">%%ORDER%%　/　冻结再训练</div>
    <h2>丢弃原控制器后，D 的优势还剩多少</h2>
    <p>固定 ViT 和视觉投影层，包括其 BatchNorm 状态。丢弃原动作编码器、共享 Transformer 和动作头。同一训练种子的两侧从完全相同的新权重起步，用同一顺序重新训练 5,623 步。两侧都关闭 Forward 和 SADL。</p>
    {main}
    <p>{caption}</p>
    <p class="mini">差距变化等于「重训 D − B」减去「原配 D − B」。正值表示差距扩大。冻结也改变了优化过程，因此差距变化不能当成因果贡献百分比。</p>
    <details><summary>六种条件与只冻结 ViT 的定位检查</summary>{extra}
    <p>另一项检查只保留 ViT，投影层随新 Actor 一起重训。以下只比较留出起点。这项检查帮助区分投影前后的可用性，无法单独分解每个网络模块的贡献。</p>
    {h}<p>只冻结 ViT 时，D 比 B 高 {f(e["h_D-B"]["mean"])} 个百分点。与同时冻结投影层相比，差距变化 {measure(e["projection_change"])} 个百分点（{band(e["projection_change"], 1)}）。优势在投影之前已经可用，重新学习投影层会同时改变优化过程。</p>
    <p>冻结训练把训练图像的 ViT 输出缓存一次，保存为 FP32，计算采用 CPU BF16 混合精度。正式闭环重新从原始画面编码，使用同机 FP32 路径。主冻结实验保留 SIGReg，它在固定 Z 后对新控制器梯度为零。定位检查中投影层可训练，SIGReg 恢复对它的约束。</p>
    {precision_panel(db["seeds"])}
    </details>
    </section>"""


def factors_panel(db, caption):
    from check_push import GROUPS
    from quick_tables import conditional

    base = db["conditions"]["novel"]
    cells = base["rates"]
    x = base["factorial"]
    groups = []
    for name, bits in GROUPS.items():
        a = cells[name]
        groups.append(
            [name, *["✓" if flag else "·" for flag in bits], *[per(i) for i in a["by_seed"]], per(a["mean"])]
        )
    body = table(
        ["组别", "Forward", "Local", "SADL", *[str(s) for s in db["seeds"]], "均值"],
        groups,
        "完整八组",
        "全部使用 Goal 和 SIGReg",
        [list(cells).index(g) for g in "BDE"],
    )
    contrast_rows = [
        [
            label(k),
            *[signed(t) for t in x[k]["by_seed"]],
            signed(x[k]["effect"]),
            band(x[k], 1, "sim_low", "sim_high"),
        ]
        for k in ITEMS
    ]
    intervals = table(
        ["主效应与交互", *[str(s) for s in db["seeds"]], "均值", "95% 同时区间"],
        contrast_rows,
        "成功率变化",
        "单位为百分点，固定训练种子",
    )
    components = list(conditional(x))
    splits = table(
        ["考察因素", "固定条件", "对照", *[str(s) for s in db["seeds"]], "均值", "95% 单项区间"],
        [
            [
                name,
                setting,
                display,
                *[signed(v, 1) for v in data["by_seed"]],
                signed(data["effect"]),
                band(data, 1, "low", "high"),
            ]
            for name, setting, display, data in components
        ],
        emph=[idx for idx, item in enumerate(components) if item[2] in ("D − B", "E − D")],
    )
    return f"""<section id="factors"><div class="cap">%%ORDER%%　/　完整因子实验</div>
       <h2>三项训练信号是否相互增强</h2>
       <p>{caption}</p>{intervals}
       <details open><summary>八组逐种子成功率和计算口径</summary>{body}
       <p>主效应取其余开关固定时四个配对差的平均。二阶交互取差中之差，再对第三个开关的两个状态平均。三阶交互是打开 SADL 前后，Forward 与 Local 二阶交互的变化。正值代表在成功率加法尺度上的额外收益。三项都开的 E 与单个基线 A 的差不能直接当作协同。</p>
       <p>这里对 7 个效应采用同一批 20,000 次配对姿态组重采样，按最大标准化偏差给出同时区间。三次训练逐列展示，区间不覆盖重新训练的随机性。</p></details>
       <details><summary>固定其他开关后，每项贡献有多大</summary>
       <p>前十二行每次只开一个开关，后六行在第三项固定时看另两项如何相互影响。高亮的两行对应前面的主比较。这里显示单项场景区间，用来解释构成，协同判断以上面的七项同时区间为准。</p>{splits}</details></section>"""


def probe_panel(db, caption):
    from metrics import OUT, read

    diag = read(OUT / "readout.json")
    assert diag["seeds"] == db["seeds"]
    metrics = diag["summary"]
    labels = {
        "z_now": "当前姿态",
        "hist_z_5": "示范后 5 步位移",
        "hist_z_25": "示范后 25 步位移",
        "response_z": "相反指令的物块响应",
        "expert_pair": "下一块专家动作",
    }

    def rows(items):
        body = []
        for k, title in items.items():
            e = metrics[k]
            body.append(
                [
                    title,
                    f"{e['n']:,}",
                    *[f(e[g]["mean"], 3) for g in "BDE"],
                    signed(e["D-B"]["mean"], 3),
                    band(e["D-B"], 3),
                ]
            )
        return table(["可解码变量", "测试数", "B", "D", "E", "D − B", "差值的 95% 区间"], body)

    other = rows(
        dict(
            h_now="ViT 当前姿态",
            hist_h_5="ViT 与历史预测 5 步位移",
            hist_h_25="ViT 与历史预测 25 步位移",
            response_hist="仅历史预测受控响应",
            response_hist_h="ViT 与历史预测受控响应",
            response_hist_z="Z 与历史预测受控响应",
            expert_history="仅历史预测专家动作",
            expert_current="Z 与历史预测专家动作",
            expert_visual_only="当前及目标图和交互项",
        )
    )
    mapped = read(OUT / "mapped_readout.json")
    mrows = []
    for ref in ["D", "B"]:
        for kind, tag in [
            ("native", "原配"),
            ("self_ridge", "同源对齐"),
            ("direct", "直接交换"),
            ("mapped", "跨模型对齐"),
        ]:
            sub = [x for x in mapped if x["reference"] == ref and x["transform"] == kind]
            assert sorted(x["seed"] for x in sub) == db["seeds"]
            mrows.append(
                [
                    ref,
                    tag,
                    *[
                        f(sum(v[k] for v in sub) / len(sub), 3)
                        for k in ("intent_skill", "now", "response", "commands")
                    ],
                ]
            )
    cross = table(["读出器来源", "输入方式", "意图位移得分", "姿态 R²", "受控响应 R²", "动作 R²"], mrows)
    return f"""<section id="readouts"><div class="cap">%%ORDER%%　/　表征诊断</div>
    <h2>从冻结的视觉特征里能读出什么</h2>
    <p>{caption}</p>{rows(labels)}
    <p class="mini">表中使用目标各分量 R² 的平均值。1 代表完全拟合，0 相当于预测测试集均值，负值表示误差更大。线性读出器只在训练集拟合，评测时不参与控制。下列任务的输入和难度不同，宜在同一行比较 B、D、E。</p>
    <details><summary>展开输入定义、投影前特征与固定读出器交换</summary>
    <p>当前姿态只用当前 Z 预测推杆和物块位置、物块角度的正余弦。示范位移用当前 Z 和前 5 步历史，预测物块的平移和旋转。下一块专家动作使用 Z、目标 Z 减当前 Z、历史。训练样本 {diag["train"]:,} 条，岭回归强度固定为 0.001。</p>
    <p>受控响应测试对每个起点分四次沿水平和垂直两个方向施加 5 步正、反指令，比较正反两次物块最终位姿的差。只用当前 Z 做线性读出。保留四次轨迹都在场内的配对样本，训练 {diag["controlled_train"]:,} 条。它比单纯预测专家轨迹更能检验对接触结果的敏感性，仍无法单独证明模型掌握了完整物理规律。</p>
    {other}
    <p>固定读出器检查把训练得到的读出权重留在右侧模型，对其输入做同源或跨模型映射。这里的读出器独立于 Actor。「同源对齐」先把自身表征映回自身，用于检查岭惩罚本身的影响。意图位移得分基于当前图到目标图的 Z 差，按 1 减总平方误差与真实位移总平方和之比计算。</p>{cross}
    </details></section>"""


def opening(db):
    from build import card, deck

    c = db["conditions"]
    d = c["novel"]
    e = d["effects"]
    r = d["rates"]
    delta = e["frozen_D-B"]

    def item(key, title, line):
        return card(title, signed(e[key]["mean"]), line, "个百分点")

    def rate(g):
        return per(r[g]["mean"])

    takeaway = (
        "丢弃原控制器，用相同的初始权重分别重训，D 的视觉特征仍有优势。"
        if delta["minimum"] > 0 and delta["lo"] > 0
        else "丢弃原控制器后，三次训练未能一致确认 D 的视觉特征有明显优势。"
    )
    heading = (
        "推 T 时，训练阶段预测未来就能带来收益"
        if e["D-B"]["minimum"] > 0
        else "训练时预测未来，对控制有多大帮助？"
    )
    return dict(
        TITLE="INTACT · 预测未来怎样影响控制 | 本机补充实验",
        KICKER="PushT ＋ RoboTwin　/　训练、特征与控制",
        STAGE="三组配对种子",
        HEADING=heading,
        SUMMARY=f"PushT 留出起点上，加入 Forward 后，成功率从 {rate('B')} 变为 {rate('D')}。每执行 5 个动作就重新读图，全程没有用预测器选动作。{takeaway}在 RoboTwin 的两项三维操作中，尚未看到稳定收益。",
        LANDING=deck(
            item("D-B", "加入 Forward", f"B {rate('B')}　→　D {rate('D')}"),
            item("E-D", "再加 SADL", f"D {rate('D')}　→　E {rate('E')}"),
            item("frozen_D-B", "冻结视觉后，D 与 B 的差值", f"B {rate('frozen_B')}　→　D {rate('frozen_D')}"),
        ),
    )


def before(db, add, styles):
    styles.append("findings.css")
    t = db["conditions"]
    z = t["novel"]["effects"]
    main = z["D-B"]
    sadl = z["E-D"]
    cold = t["cold"]["effects"]["E-D"]
    far = t["far"]["effects"]["D-B"]
    if sadl["maximum"] < 0:
        judgment = "加入 SADL 后，主条件三次都下降，当前建议优先用 D。"
        if sadl["hi"] >= 0:
            judgment += f"平均差的 95% 场景区间为 {band(sadl)}，仍包含零。"
    elif sadl["minimum"] > 0:
        judgment = "三次训练中，加入 SADL 都提高了主条件成功率。"
    else:
        judgment = "SADL 在三个种子上没有一致的提升。"
    caption = (
        f"Forward 在 {main['positive_groups']} / 18 个留出姿态组上的平均差为正，远目标上为 {signed(far['mean'])} 个百分点。"
        + judgment
        + f"清空初始历史后，SADL 的三个差值分别为 {compact(cold)} 个百分点。"
    )
    add(seeds_panel(db, caption), "训练", "robust")
    new = z["frozen_D-B"]
    change = z["frozen_change"]
    if new["minimum"] > 0 and new["lo"] > 0:
        detail = "用相同初始化分别重训后，D 在三个种子上仍领先，支持 Forward 让视觉特征更适合控制。"
    elif new["maximum"] < 0:
        detail = "在这套重训条件下，B 的视觉特征更适合新的控制器。"
    else:
        detail = "新控制器下的三次比较不足以确认 D 的视觉特征稳定占优。"
    if change["hi"] < 0:
        detail += "原配差距更大。共享网络与表征的共同适应、联合优化、重训难度都可能解释这部分变化。"
    if change["lo"] <= 0 <= change["hi"]:
        detail += (
            f"与原配相比，优势变化 {measure(change)} 个百分点（{band(change, 1)}），没有观察到明显缩小。"
        )
    caption = f"重训后的配对差为 {measure(new)} 个百分点，95% 场景区间为 {band(new)}。" + detail
    from metrics import OUT, read

    robustness = read(OUT / "precision_pair.json")
    if robustness["seeds"] == db["seeds"]:
        full = robustness["fp32"]
        delta = robustness["fp32_minus_joint"]
        assert abs(robustness["joint"]["mean"] - main["mean"]) < 1e-7
        caption += (
            f"把训练用的视觉特征改为 GPU 全精度提取，再重训三对控制器，D 仍领先 {f(full['mean'])} 个百分点。"
            f"这比联合训练时的差距变化了 {measure(delta)} 个百分点（{band(delta, 1)}）。"
        )
    add(frozen_panel(db, caption), "冻结", "freeze")


def same_case_table(db):
    from metrics import OUT, read

    case = read(OUT / "recovery.json")
    assert case["seeds"] == db["seeds"]
    conditions = case["conditions"]
    rows = []
    for k in SIX:
        for direction in ("BD", "DB"):
            r = conditions[k][direction]["total"]
            assert abs(100 * db["conditions"][k]["recovery"][direction] - r["net_pct"]) < 1e-7
            rows.append(
                [
                    TESTS[k],
                    "/".join(direction),
                    f"{r['lost']:,}",
                    f"{r['regained']:,}",
                    per(r["same_pct"]),
                    f"{f(r['lo'], 1)} 至 {f(r['hi'], 1)}",
                    f"{r['other']:,}",
                    per(r["net_pct"]),
                ]
            )
    tb = table(
        ["条件", "组合", "直换丢失", "其中恢复", "同回合恢复率", "95% 区间", "原配未成功", "成功率缺口恢复"],
        rows,
        emph=(0, 1),
    )
    e = conditions["novel"]["DB"]["total"]
    return f"""<details><summary>对齐后恢复的是原先能完成的那些回合吗</summary>
    <p>以 D/B 留出起点为例。线性对齐把成功率缺口缩小了 {per(e["net_pct"])}。在 B/B 能完成、换成 D/B 失败的 {e["lost"]:,} 个回合中，对齐后有 {e["regained"]:,} 个重新成功，占 {per(e["same_pct"])}。还有 {e["other"]:,} 个回合是 B/B 没有完成、对齐后成功的。</p>
    {tb}
    <p class="mini">每个回合按训练种子和起点配对。「直换丢失」只统计原配成功且交换失败的回合。「同回合恢复率」用其中对齐后重新成功的数量除以丢失数。这里先合并三个种子的计数，按同一场景整组重采样，区间为百分比。「原配未成功」仅列在对齐后成功的回合。最右列按总成功率计算，可能包含其他起点的收益。</p></details>"""


def ridge_check(db):
    from metrics import OUT, read

    ridge = read(OUT / "ridge_control.json")
    assert ridge["seeds"] == db["seeds"]
    d = db["conditions"]["novel"]["rates"]
    rows = []
    for g, item in ridge["results"].items():
        assert item["native"]["hits"] == d[g]["hits"]
        rows.append(
            [
                g + "/" + g,
                per(item["native"]["mean"]),
                per(item["mapped"]["mean"]),
                signed(item["effect"]["mean"]),
                band(item["effect"], 1),
            ]
        )
    tb = table(["原配组合", "保持原样", "同源对齐", "变化", "95% 场景区间"], rows)
    gains = [
        v
        for cond in SIX
        for key in ("BD_lin-raw", "DB_lin-raw")
        for v in db["conditions"][cond]["effects"][key]["by_seed"]
    ]
    assert len(gains) == len(db["seeds"]) * 12
    improved = sum(x > 0 for x in gains)
    e = db["conditions"]["novel"]["effects"]
    gap = e["frozen_D-B"]
    summary = (
        f"共 {len(gains)} 次比较（两个方向、六种条件、三个训练种子），其中 {improved} 次在对齐后提高。"
        f"在留出起点上，B/D 和 D/B 对齐后仍比对应 Actor 的原配低 {f(-e['BD_lin-native']['mean'])} 和 {f(-e['DB_lin-native']['mean'])} 个百分点。"
        f"同一套 D 特征交给从头训练的 Actor，则领先冻结 B 的结果 {f(gap['mean'])} 个百分点。"
        "交换衡量的是现有控制器能否直接使用另一套特征。冻结重训更能回答这些特征能否被新的控制器利用。"
    )
    return f"""<p>{summary}</p>{same_case_table(db)}<details><summary>线性映射自身会损失多少控制性能</summary>
    <p>单独在留出起点做对照，保持原配组合，用同一训练帧、相同的岭惩罚把 Z 映射回自身。这个检查可以估计正则化本身带来的影响。跨模型时输入分布和拟合残差也会改变。</p>
    {tb}<p>这 {sum(x["n"] for x in ridge["checks"]):,} 次附加回合独立统计，未并入主表。</p></details>"""


def shapes(db):
    t = db["conditions"]
    rows = []
    for name in ("standard", "short", "elbow"):
        d = t[name]
        line = [TESTS[name]]
        for key in ["D-B", "frozen_D-B"]:
            q = d["effects"][key]
            line.extend([signed(q["mean"]), band(q, 1)])
        rows.append(line)
    entries = table(["外形", "原配 D − B", "95% 区间", "冻结重训差", "95% 区间"], rows)
    changes = [v for v in db["changes"] if v["start"] == "standard" and v["effect"] == "D-B"]
    assert len(changes) == 2
    note = "，".join(
        f"{TESTS[v['end']]} 的 D − B 变化为 {measure(v)} 个百分点（{band(v, 1)}）" for v in changes
    )
    short, elbow = [t[key]["effects"]["frozen_change"] for key in ("short", "elbow")]
    extra = ""
    if max(short["hi"], elbow["hi"]) < 0 and all(
        t[k]["effects"]["frozen_D-B"]["lo"] > 0 for k in ("short", "elbow")
    ):
        extra = (
            "<p>换掉原控制器后，D 在两种新外形上仍明显领先，但领先幅度有所缩小。"
            f"短 T 的变化为 {measure(short)} 个百分点（{band(short, 1)}），L 形为 {measure(elbow)} 个百分点（{band(elbow, 1)}）。"
            "这为表征与控制器共同适应留下了解释空间，重训本身也可能带来差异。</p>"
        )
    return f"""<section id="shapes"><div class="cap">%%ORDER%%　/　泛化范围</div>
    <h2>换成短 T 和 L 形后，优势能否保留</h2>
    <p>比较同一批 600 个起点时，先看新外形的绝对成功率，再看相对标准 T 的优势变化。每种外形沿同一类可达轨迹生成自己的目标，目标难度可能不同。</p>
    {entries}
    <p>与标准 T 相比，{note}。变化区间基于同一起点的差中之差。这里检验了几何变化下的表现，跨任务泛化仍需单独测试。</p>
    {extra}
    <p class="mini">本轮预测器在所有部署组合中都未参与动作决策，因此可以检验训练时加入 Forward 的净收益。本轮只有一种观测频率，无法估计反馈频率与预测器之间的交互。</p>
    {earlier_experiment()}
    </section>"""


TASKS = {"adjust_bottle": "调瓶", "grab_roller": "抓滚筒"}


def rt_results(seeds):
    from metrics import P1, OUT, read

    folder = P1 / "robotwin"
    diag = OUT / "robotwin"
    pack = {}
    for task, title in TASKS.items():
        cfg = read(folder / task / "selection.json")
        assert cfg["training_seeds"] == seeds and cfg["test_scenes"] == digest(
            folder / task / "scenes/test.json"
        )
        assert not cfg["forecast"]
        a = pack[task] = dict(choice=cfg)
        for name in ("test", "pinch", "approach", "held"):
            p = diag / (task + "_clean_" + name + ".json")
            if name != "test" and not p.exists():
                continue
            info = read(p)
            assert info["task"] == task and info["split"] == name
            assert info["n"] == (50 if name == "test" else 10) and info["seeds"] == seeds
            assert (
                info["actor_replay"] and info["pairing"] and info["raw_trials"] == info["n"] * 2 * len(seeds)
            )
            a[name] = info
        teacher = read(diag / (task + "_clean_teacher.json"))
        assert teacher["seeds"] == seeds and teacher["episodes"] == 10
        a["teacher"] = teacher
        extra = diag / (task + "_still.json")
        if extra.is_file():
            v = read(extra)
            assert v["seeds"] == seeds and v["n"] == 50 and v["task"] == task and v["first_block_verified"]
            assert v["paired_trials"] == len(seeds) * 100
            a["still"] = v
        q = diag / (task + "_guided_test.json")
        if q.exists():
            check = read(q)
            assert check["audit"] and check["split"] == "test" and check["n"] == 50
            assert check["seeds"] == seeds and check["records"] == 350
            a["guided"] = check
    return pack


def ci_arm(q):
    if "upper_any_scene_95" in q:
        return "全零"
    return band(q["effects"]["D-B"], 1)


def pairs_hits(q, k):
    r = q["rates"][k]
    return " / ".join(str(y) for y in r["hits"])


def rt_line(label, q):
    return [label, *[per(q["rates"][g]["mean"]) for g in "BD"], measure(q["effects"]["D-B"]), ci_arm(q)]


def rt_diagnosis(control):
    rows = []
    teacher = []
    prefix = []
    for task, name in TASKS.items():
        a = control[task]
        for k, m in [
            ("contact", "触物"),
            ("grip", "闭爪"),
            ("contact_closed", "同时触物和闭爪"),
            ("grasp", "闭爪触物且抬升"),
            ("sustained", "维持 3 步"),
        ]:
            rows.append(rt_line(f"{name} · {m}", a["test"]["metrics"][k]))
        for k, tag in [("held", "初始位姿"), ("approach", "接近后"), ("pinch", "闭爪前")]:
            if k in a:
                prefix.append(rt_line(f"{name} · {tag}", a[k]["metrics"]["success"]))
        x = a["teacher"]["summary"]
        for metric, title in [
            ("teacher_mae", "正常读图"),
            ("static_change", "改用初始图后误差变化"),
            ("persistence_mae", "重复上次指令"),
        ]:
            q = x[metric]
            teacher.append(
                [
                    f"{name} · {title}",
                    *[f(q[g]["mean"], 4) for g in "BD"],
                    signed(q["D-B"]["mean"], 4),
                    band(q["D-B"], 4),
                ]
            )
    header = ["任务与事件", "B", "D", "D − B", "95% 场景区间"]
    events = table(header, rows)
    extras = ""
    if prefix:
        extras = f"""<details><summary>给定专家接近动作后，控制器能否接手</summary>
        <p>每个任务另有 10 条完全留出的示范场景。「接近后」在专家夹爪首次开始闭合前 10 至 14 步交接，「闭爪前」在闭合前 0 至 4 步交接。交接后只用自己的新动作，专家提供的前缀占用 400 步总预算。每个训练种子给两组相同的前缀。</p>
        {table(header, prefix)}
        <p>这里考察的是已知接近路径条件下的控制能力。与从零开始的正式 50 个场景分开统计。这些小样本区间只用于诊断。</p></details>"""
    return f"""<details><summary>接触、闭爪、抬升与持续抓取</summary>
    {events}
    <p>这是从初始位姿开始的同一批回合。每条关节指令结束时单独记录物体和夹爪状态。抬升指同时接触、闭爪且物体中心较初始位置升高至少 2 cm。持续要求连续 3 条指令达到此条件。滚筒要求双侧闭爪，但接触量本身不要求两侧同时触物。完整任务成功另用环境自带的判断函数。</p>{gripper_panel(control)}</details>
    {extras}
    <details><summary>给定专家历史时的下一块动作误差</summary>
    <p>使用训练之外的最后 10 条示范，每次重新提供真实图像与专家历史，独立预测下 5 条指令。按训练集中相对关节变化的标准差归一化，先按示范取平均绝对误差，再对示范和种子等权平均。正常读图误差越低越好。固定初始图后的正变化代表实时图像有助于降低误差。</p>
    {table(["输入与参考", "B", "D", "D − B", "95% 示范区间"], teacher)}
    <p>重复指令的误差作为不使用策略的参考。单步模仿误差与长时间闭环成功率衡量不同能力。</p>
    </details>"""


def guide_table(control):
    rows = []
    for task, name in TASKS.items():
        c = control[task]
        if "guided" not in c:
            continue
        x = c["guided"]["summary"]
        for k, text in [("success", "任务成功"), ("grasp", "闭爪触物且抬升"), ("sustained", "维持 3 步")]:
            y = x[k]
            p = y["paired"]
            a, b = (p["rates"][g]["mean"] for g in "BD")
            delta = p["effects"]["D-B"]
            ci = band(delta, 1) if a + b > 0 else "全零"
            rows.append(
                [
                    name + " · " + text,
                    f"{per(y['reference_rate'])} <small>({y['reference_hits']}/50)</small>",
                    per(a),
                    per(b),
                    measure(delta),
                    ci,
                ]
            )
    if not rows:
        return ""
    tab = table(["辅助实验", "平均轨迹", "B 修正", "D 修正", "修正 D − B", "95% 场景区间"], rows)
    details = []
    notes = []
    for task, name in TASKS.items():
        if "guided" not in control[task]:
            continue
        item = control[task]["guided"]["summary"]["success"]
        a = item["paired"]["effects"]["D-B"]
        b, d = item["B-reference"], item["D-reference"]
        details.append([name, compact(a, 1), measure(b), band(b, 1), measure(d), band(d, 1)])
        if b["hi"] < 0 and d["hi"] < 0:
            notes.append(
                f"{name}直接回放训练集平均轨迹就能成功 {item['reference_hits']}/50，加入两种学习修正后的平均成功率都更低。不能把辅助实验的高分归给模型。"
            )
        if a["maximum"] < 0 and a["hi"] < 0:
            notes.append(
                f"{name}采用修正策略时，D 在三个种子上都低于 B。这一结果只适用于有时间和平均轨迹信息的控制器。"
            )
    comparison = table(
        ["任务", "三次 D − B", "B 减平均轨迹", "95% 区间", "D 减平均轨迹", "95% 区间"], details
    )
    return f"""<h3>给两组相同的训练轨迹作参考</h3>
    <p>单独按训练集目标模板分组，逐时刻计算平均指令。先只回放这条平均轨迹，再让 B 和 D 分别学习每个时刻的修正量。两组重新从同一初始化训练。这给了控制器额外的时间和轨迹信息，必须对照平均轨迹本身。</p>
    {tab}<p>{"".join(notes)}</p><details><summary>修正模型相对平均轨迹的成功率变化</summary>
    {comparison}<p class="mini">单位为百分点。在原有 50 个场景独立测试。平均轨迹是确定性参考，只运行一次。修正模型各有 3 个训练种子，仍然每 5 步重新观察。</p></details>"""


def rt_panel(db):
    from metrics import P1, read

    c = rt_results(db["seeds"])
    db["robotwin"] = c
    folder = P1 / "media/robotwin"
    assets = read(folder / "manifest.json")
    assert assets["sha256"] == digest(folder / "episodes.json")
    assert assets["tasks"] == list(TASKS) and assets["guided"] == [
        task for task in TASKS if "guided" in c[task]
    ]
    db["rtMedia"] = read(folder / "episodes.json")
    assert all(x["split"] == "test" for x in db["rtMedia"])
    rows = []
    meta = []
    choices = []
    captions = []
    for task, name in TASKS.items():
        a = c[task]
        y = a["test"]
        s = y["metrics"]["success"]
        cfg = a["choice"]
        kind = {"absolute": "绝对指令", "relative": "相对变化"}[cfg["kind"]]
        rows.append([name, pairs_hits(s, "B"), pairs_hits(s, "D"), *rt_line(name, s)[1:]])
        meta.append(
            [
                name,
                y["training_success"],
                f"{y['windows']:,}",
                y["rejected"],
                f"{y['goal_matches']}/50",
                kind,
                f"{y['decisions']:,}",
            ]
        )
        for opt in cfg["options"]:
            result = opt["counts"]
            title = {"absolute": "绝对", "relative": "相对"}[opt["kind"]]
            choices.append(
                [
                    name,
                    title,
                    *[result[q] for q in ["success", "grasp", "contact_closed", "contact"]],
                    "✓" if opt["kind"] == cfg["kind"] else "",
                ]
            )
        if "upper_any_scene_95" in s:
            top = per(100 * s["upper_any_scene_95"])
            captions.append(
                f"{name}的六个模型均未完成任务。按 50 个独立场景计算，任一已测模型成功这一事件的单侧 95% 上限为 {top}。全零无法证明两种训练方式等价。"
            )
        else:
            e = s["effects"]["D-B"]
            captions.append(f"{name}的逐种子配对差为 {compact(e)} 个百分点。")
    table1 = table(
        ["任务", "B 成功次数", "D 成功次数", "B 均值", "D 均值", "D − B", "95% 场景区间"],
        rows,
        "完整任务成功率",
        "依次为 3072、3073、3074。每个数字的分母是 50。",
    )
    table2 = table(["任务", "训练示范", "训练窗口", "不稳定初态", "匹配目标", "动作形式", "读图次数"], meta)
    table3 = table(["任务", "指令", "成功", "抬升", "闭爪接触", "触物", "选中"], choices)
    return f"""<section id="robot"><div class="cap">%%ORDER%%　/　RoboTwin 2.0</div>
    <h2>从推 T 到三维抓取</h2>
    <p>调瓶和双手抓滚筒各自从头训练 B、D。比较对象是训练方法。每个任务选 50 个固定的新场景，三次训练都在同一批场景从初始位姿独立执行，最多 400 个关节指令。下表只认原环境的任务成功判定。</p>
    {table1}<p>{"".join(captions)}</p>
    {scarce_success(c)}
    {grasping_summary(c)}
    {sensor_control(c)}
    {guide_table(c)}
    {source("robot_view.html")}
    <p class="mini">回放包括首个固定场景和有结果差异时的首个相应案例。帧取自控制器实际输入与末帧，按指令条数同步。选择案例用于观察失效方式，成功率按所有场景计算。</p>
    {rt_diagnosis(c)}
    {robot_coverage(c)}
    <details><summary>训练来源、场景固定、动作表示与实现边界</summary>
    {table2}
    <p>两项任务均取 <a href="https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186">demo_clean</a> 前 40 条官方轨迹。重新运行指令，仅使用能复现原任务成功的轨迹训练。最后 10 条独立保留。部署从头部相机初始画面检索训练集中的目标图，模型只收到当前 RGB、固定目标 RGB 和上个动作块。每块输出 5 × 14 维关节与夹爪指令。未输入环境状态或未来画面。表中目标匹配按物体型号和目标侧事后核对。</p>
    <p>开发使用独立种子 4002 和 8 个新场景。先测相对指令，停滞时比较绝对指令。下表按 B、D 合计 16 回合，依次按成功、抬升、闭爪接触、接触选出共享设置。正式训练各 1,600 次更新，每批 16 个样本，每对只改 Forward 权重。开发和正式场景都不参与拟合。</p>
    {table3}
    <p>正式测试从种子 100000 起，保留依次出现的前 50 个能稳定初始化的场景。单独记录并跳过环境拒绝的不稳定初态。未按专家能否完成进一步筛选。调瓶按功能点的指定侧与高度判定，滚筒按双侧闭爪和滚筒高度判定。</p>
    <p>代码使用 <a href="https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5">RoboTwin 固定版本</a> 的 ALOHA、TOPP、物理步进和原任务成功函数，采用单头部相机、CPU 渲染、关闭阴影、SAPIEN 3.0.3，不运行专家规划器。全部控制记录从保存的观测重新计算，另抽取实际轨迹从场景重置重放。该设置用于本机配对实验，不能直接对比官方榜单。</p>
    </details></section>"""


def after(db, add, styles):
    from metrics import OUT, read

    add(shapes(db), "形状", "shapes")
    probes = read(OUT / "readout.json")["summary"]

    def delta(k):
        return signed(probes[k]["D-B"]["mean"], 3)

    caption = (
        f"加入 Forward 后，从当前特征读出姿态的 R² 变化为 {delta('z_now')}。"
        f"对接下来 5 步和 25 步的示范位移，差值为 {delta('hist_z_5')} 和 {delta('hist_z_25')}。"
        f"在固定动作干预下，物块响应可预测性的变化为 {delta('response_z')}。"
        f"只取投影前的 ViT 特征并加入动作历史，5 步和 25 步的差值为 {delta('hist_h_5')} 和 {delta('hist_h_25')}。"
        "输出 Z 最清晰的变化是更容易读出不同动作会怎样影响物块。仅凭 Z 还看不出对专家 25 步后位移的稳定改善。线性可读性无法判定控制器实际用了哪些信息。"
    )
    add(probe_panel(db, caption), "表征", "readouts")
    if db.get("paired_stage"):
        add(rt_panel(db), "抓取", "robot", "robot_view.js")
        return
    x = db["conditions"]["novel"]["factorial"]
    positive = [label(k) for k in ITEMS[3:] if x[k]["sim_low"] > 0]
    negative = [label(k) for k in ITEMS[3:] if x[k]["sim_high"] < 0]
    caption = (
        f"八组等权比较，Forward、Local 和 SADL 的平均效应分别为 {signed(x['F']['effect'])}、"
        f"{signed(x['L']['effect'])}、{signed(x['S']['effect'])} 个百分点。"
    )
    counts = [
        sum(v > 0 for k in terms for v in x[k]["by_seed"])
        for terms in (
            ("C-A", "D-B", "H-F", "E-G"),
            ("B-A", "D-C", "G-F", "E-H"),
            ("F-A", "G-B", "H-C", "E-D"),
        )
    ]
    if counts[:2] == [12, 12]:
        caption += f"固定其余两项，每项有 4 种设置、3 个种子。加入 Forward 和加入 Local 各有 12 次比较，全部提高。加入 SADL 只有 {counts[2]} 次提高。"
    if x["S"]["sim_high"] < 0:
        caption += "SADL 的总体负效应综合了四种设置，E 与 D 只比较其中一种。"
    if not positive and not negative:
        caption += "三个两两交互和三阶交互的同时区间都包含零。"
    if not positive:
        caption += "建议保留 Forward 和 Local。两项各有收益，未发现明确的额外正协同。"
    else:
        caption += "有正协同证据的组合是" + "、".join(positive) + "。"
    pair_negative = [label(k) for k in ITEMS[3:] if len(k) == 2 and x[k]["sim_high"] < 0]
    if pair_negative:
        caption += "、".join(pair_negative) + " 呈负交互，意味着一起打开时的增益低于两项各自增益之和。"
    if label("FLS") in negative:
        caption += "三阶交互为负，表明加入 SADL 后 Forward 与 Local 的二阶交互减弱。"
    add(factors_panel(db, caption), "八组", "factors")
    add(rt_panel(db), "抓取", "robot", "robot_view.js")


def feedback(db):
    from metrics import OUT, read

    info = read(OUT / "timing.json")
    assert info["seeds"] == db["seeds"]
    t = info["tests"]["novel"]
    steps = [str(i) for i in range(5, 51, 5)]
    table1 = table(
        ["累计步数", "B", "D", "E", "D − B", "95% 区间", "冻结 B", "冻结 D"],
        [
            [
                s,
                *[per(t[s]["rates"][q]["mean"]) for q in "BDE"],
                measure(t[s]["effects"]["D-B"]),
                band(t[s]["effects"]["D-B"], 1),
                *[per(t[s]["rates"]["frozen_" + q]["mean"]) for q in "BD"],
            ]
            for s in steps
        ],
        emph=[4, 9],
    )
    m = [measure(t[s]["effects"]["D-B"]) for s in ("5", "25", "50")]
    return f"""<details><summary>第几个动作块开始出现差距</summary>
    <p>留出起点从第一个原始动作开始逐步计分。D − B 在第 5、25、50 步的累计差分别为 {"、".join(m)} 个百分点。第 5 步时策略还没有机会使用第二次观测。第 25 步是生成目标图时采用的示范时长。</p>
    {table1}<p>所有时点的分母都包括最初的全部案例。较晚的成功同时依赖更长的动作预算、早期控制质量和后续观测，不能当成反馈频率本身的因果效应。</p>
    </details>"""


def earlier_experiment():
    from metrics import OUT, read

    records = read(OUT / "p0_anchor.json")
    plan, freq = records["planning"], records["frequency"]
    before, after = records["milliseconds"]
    assert plan["n"] == freq["n"] == 300 and plan["max_step_error"] == 0
    a, b = freq["success"]
    return f"""<details><summary>上一轮 P0 对反馈频率做过什么检查</summary>
    <p>单独回查 P0 存档。常规划分的一套 INTACT + SADL 每 5 步读图。每次计算 5 块只执行首块，以及仅计算首块，两种做法在 300 个回合里执行的所有动作都相同，均成功 {plan["success"][0]} 次。单次推理中位数由 {f(before)} ms 降到 {f(after)} ms。该划分有训练轨迹重叠，主要用于检查实现。</p>
    <p>另一个按完整姿态组留出的 P0 模型从每 25 步改为每 5 步读图。在同一批 300 个案例上，成功次数由 {a} 增至 {b}，新增 {freq["gains"]} 次，减少 {freq["losses"]} 次。它同时改变了重新读图频率和连续执行的预测块数。两项检查分属不同模型和划分，无法组合成一个完整的频率与预测器对照实验。</p></details>"""


def gripper_panel(control):
    from metrics import OUT, read

    rows = []
    for task, title in TASKS.items():
        flow = read(OUT / f"robotwin/{task}_gripper.json")
        assert flow["seeds"] == control[task]["test"]["seeds"]
        for g, tag in [("expert", "训练示范"), ("B", "B"), ("D", "D")]:
            x = flow["summary"][g]
            vals = [x[k]["median"] for k in ["contact", "close", "contact_closed"]]
            rows.append(
                [
                    title + " · " + tag,
                    f"{x['close']['count']}/{x['episodes']}",
                    *[f(j, 1) if j is not None else "—" for j in vals],
                    f(x["median_min_open"], 3),
                ]
            )
    body = table(["任务 · 控制器", "闭爪回合", "首次接触", "首次闭爪", "首次闭爪触物", "最小开度"], rows)
    return f"""<h3>夹爪动作是否到位</h3>{body}
    <p class="mini">这项探索性检查按回合统计。三个首次事件列为发生该事件的回合中，第一次满足条件的指令编号中位数。未发生时留空。开度取关节控制指令中的归一化夹爪值，0 表示关紧。调瓶只看目标手，滚筒取两侧较大的开度，小于 0.2 才算闭爪。最后一列取每回合最小开度的中位数。示范与正式测试来自不同场景，时间仅作诊断。</p>"""


def grasping_summary(control):
    a = control["grab_roller"]
    m = a["test"]["metrics"]

    def count(k, g):
        return sum(m[k]["rates"][g]["hits"])

    pairs = []
    for g in "BD":
        touch = count("contact_closed", g)
        lift = count("grasp", g)
        assert touch >= lift
        pairs.append(
            f"{g} 有 {touch} 回合闭爪触物，其中 {touch - lift} 回合从未在闭爪触物时将滚筒抬高 2 厘米"
        )
    k = m["contact_closed"]["effects"]["D-B"]
    n = 50 * len(a["test"]["seeds"])
    teach = a["teacher"]["summary"]
    desc = "。".join(pairs)
    return f"""<p>抓滚筒时，闭爪触物率的配对差为 {measure(k)} 个百分点，95% 场景区间为 {band(k, 1)}。按每组 {n} 回合计，{desc}。闭爪触物只要求一处触碰，不能保证两手已经抓稳。</p>
    <p>给定专家历史，D 的下一块动作误差相比 B 变化 {measure(teach["teacher_mae"]["D-B"], n=4)}。将当前图固定为起始图时，B 和 D 的误差分别变化 {measure(teach["static_change"]["B"], n=4)}、{measure(teach["static_change"]["D"], n=4)}。这种离线比较每五步都提供正确的动作历史。</p>"""


def sensor_control(control):
    rows = []
    lines = []
    for task, label in TASKS.items():
        if "still" not in control[task]:
            continue
        a = control[task]["still"]
        x = a["metrics"]["success"]
        for g in "BD":
            e = x["updates"][g]
            old = x["still"]["rates"][g]
            live = x["live"]["rates"][g]
            assert live["hits"] == control[task]["test"]["metrics"]["success"]["rates"][g]["hits"]
            rows.append(
                [
                    label + " · " + g,
                    per(old["mean"]),
                    per(live["mean"]),
                    measure(e),
                    "全零" if old["mean"] == live["mean"] == 0 else band(e, 1),
                    compact(e, 1),
                ]
            )
        q = x["updates"]["D-B"]
        n_hit = sum(sum(x[mode]["rates"][g]["hits"]) for g in "BD" for mode in ("live", "still"))
        if n_hit < 2:
            lines.append(f"{label}两种视觉条件合计只成功 {n_hit} 次，无法可靠判断更新画面的帮助。")
        else:
            lines.append(
                f"{label}时，实时读图对 D 的帮助减去对 B 的帮助为 {measure(q)} 个百分点，95% 场景区间为 {band(q, 1)}。"
            )
    if not rows:
        return ""
    t = table(["任务 · 组别", "仅首帧", "实时画面", "实时减首帧", "95% 场景区间", "三个种子的差值"], rows)
    return f"""<h3>不给后续画面，机器人还能完成任务吗</h3>
    <p>这是看过部分主结果后追加的对照，单独计分。相同权重、场景、目标和首块指令，后续都用自己的动作历史。仿真器照常每 5 步拍照。仅首帧条件下，控制器每次看到的都是起始画面。两侧都没有未来预测。</p>
    {t}<p>{"".join(lines)}</p>
    <p class="mini">固定首帧也会让画面和动作历史不匹配。这项干预能检验控制器是否受益于实时更新，无法确定最合适的观测频率，也不能量化真实反馈替代预测器的程度。</p>"""


def scarce_success(control):
    from metrics import P1, read
    import numpy as np

    info = control["adjust_bottle"]["test"]
    m = info["metrics"]
    tot = sum(sum(r["hits"]) for r in m["success"]["rates"].values())
    if tot != 1:
        return ""
    winners = []
    for g, record in m["success"]["rates"].items():
        for s, hits in zip(info["seeds"], record["hits"]):
            if not hits:
                continue
            src = P1 / "robotwin/adjust_bottle/clean" / str(s) / g
            for j in range(info["n"]):
                file = src / "runs/test" / f"{j:03d}.json"
                a = read(file)
                if a["success"]:
                    assert digest(file.with_suffix(".npz")) == a["trace"]
                    winners.append((g, s, a, src, file.with_suffix(".npz")))
    assert len(winners) == 1
    g, s, a, src, path = winners[0]
    audit = read(src / "audit_test.json")
    assert any(x["trace"] == a["trace"] and x["max_error"] == 0 for x in audit["physics"])
    with np.load(path) as z:
        height = z["states"][-1, 9]
        assert height > 0.9 and z["states"][-1, -1] == 1
    tag = ""
    if a["contact_closed"] and not a["grasp"]:
        tag = f"在闭爪且触物的时刻，瓶身中心最多抬高 {f(a['max_grasp_lift'] * 1000, 1)} 毫米，未达到辅助指标的 2 厘米。"
    return f"""<p>调瓶只有一次成功。模型 {s} {g} 在场景 {a["seed"]} 第 {a["commands"]} 条指令达到环境条件，指定功能点的高度为 {f(height, 5)} 米，超过 0.90 米阈值。重新载入场景逐步回放也判定成功。{tag}成功太少，难以判断两种方法谁更好。</p>"""


def precision_panel(seeds):
    from check_push import P1, read

    rows = []
    for s in seeds:
        v = [read(P1 / f"sanity/cache_{s}{g}.json") for g in "BD"]
        assert all(d["sample_size"] == 67468 and d["episodes"] == 16867 for d in v)
        assert [d["group"] for d in v] == list("BD") and [d["seed"] for d in v] == [s, s]
        rows.append([str(s), *[per(100 * d[k + "_relative_l2"]) for k in ("z", "diff") for d in v]])
    grid = table(["种子", "B 的 Z", "D 的 Z", "B 的帧间变化", "D 的帧间变化"], rows)
    return f"""<h3>缓存精度会带来多少差异</h3>
    <p>每条训练轨迹各取 4 帧，合计 67,468 帧。表中逐组列出缓存经原投影层得到的 Z 与从原图全精度提取结果之间的相对误差。将所有差值的平方和开方，再除以全精度特征的对应范数。最后两列只看同一轨迹相邻抽样帧的特征差。</p>
    {grid}<p class="mini">两侧使用同一计算精度，但误差大小可以不同。这个复核只量化了训练输入的差异。</p>
    {strict_pair()}"""


def strict_pair():
    from metrics import read, OUT

    stat = read(OUT / "precision_pair.json")
    assert stat["n"] == 1818 and stat["groups"] == 18
    seeds = stat["seeds"]
    assert seeds == [3072, 3073, 3074][: len(seeds)]
    data = stat["records"]
    assert len(data) == 4 * len(seeds)
    assert all(v["trials"] == 1818 and v["training_frames"] == 2097164 for v in data)
    v = stat["rates"]
    rows = []
    for i, s in enumerate(seeds):
        rows.append(
            [
                str(s),
                *[per(v[k]["by_seed"][i]) for k in ("B", "D", "frozen_B", "frozen_D")],
                *[signed(stat[k]["by_seed"][i]) for k in ("original", "fp32", "difference")],
            ]
        )
    if len(seeds) > 1:
        rows.append(
            [
                "等权均值",
                *[per(v[k]["mean"]) for k in ("B", "D", "frozen_B", "frozen_D")],
                *[measure(stat[k]) for k in ("original", "fp32", "difference")],
            ]
        )
    tb = table(
        ["种子", "原 B", "原 D", "全精度 B", "全精度 D", "原差值", "全精度差值", "差距变化"],
        rows,
        emph=[len(rows) - 1],
    )
    d = stat["difference"]
    x = stat["fp32"]
    delta = stat["fp32_minus_joint"]
    z = max(v["z_relative_l2"] for v in data if v["bank"] == "float32")
    status = (
        "覆盖全部三对种子。" if len(seeds) == 3 else f"当前已核验 {len(seeds)} 对，其余精度对照仍在进行。"
    )
    return f"""<h3>用全精度提取训练特征，再重训一次</h3>
    <p>发现两侧缓存误差不同后，额外为每个 Encoder 重新提取全部 2,097,164 张训练图像的特征，再从同样的初始权重、数据顺序和训练预算重训 Actor。{status}下表的「原」指上方冻结视觉特征并重训的模型。附加对照共 {3636 * len(seeds):,} 个独立计分的回合，没有增加种子数或测试起点。</p>
    {tb}<p>改用 GPU 全精度提取训练特征后，Z 相对误差最多为 {z * 100:.5f}%。D 与 B 的差距为 {measure(x)} 个百分点（95% 场景区间 {band(x, 1)}），相对原差距变化 {measure(d)} 个百分点（{band(d, 1)}）。若直接与原配联合训练比较，优势变化为 {measure(delta)} 个百分点（{band(delta)}）。这次检查同时更换了训练特征提取设备和精度，推理始终使用全精度。</p>"""


def robot_coverage(control):
    import csv
    from metrics import OUT

    supplied = ["clean_test", "clean_held", "clean_approach", "clean_pinch", "guided_test", "still"]
    if not all(
        {"test", "held", "approach", "pinch", "guided", "still"}.issubset(v) for v in control.values()
    ):
        return ""
    total = blocks = sent = 0
    identities = set()
    for task in TASKS:
        for condition, n in zip(supplied, [300, 60, 60, 60, 350, 300]):
            path = OUT / f"robotwin/{task}_{condition}_raw.csv"
            with path.open(encoding="utf-8-sig", newline="") as f:
                trial = [a for a in csv.DictReader(f) if condition != "still" or a["exp"] == "still"]
            assert len(trial) == n
            for a in trial:
                assert int(a["predictor_calls"]) == 0 and int(a["feedback_interval"]) == 5
                assert int(a["decisions"]) == (int(a["commands"]) + 4) // 5
                identity = tuple(a[k] for k in ("task", "exp", "split", "index", "training_seed", "group"))
                assert identity not in identities
                identities.add(identity)
                total += 1
                sent += int(a["commands"])
                blocks += int(a["decisions"])
    assert total == 2260
    return f"""<p class="mini">正式自主控制共 600 回合。另有 360 回合检验不同交接时机、700 回合比较平均轨迹与学习修正、600 回合固定首帧。合计 {total:,} 回合、{blocks:,} 个动作块、{sent:,} 条指令，不含专家给定的开头动作。预测器调用为零。开发和调试样例未计入。</p>"""
