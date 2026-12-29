"""Two-page offline laboratory summary. All numbers are drawn from the checked raw results."""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "p1"))
from metrics import OUT, read
from check_push import P1, SEEDS, SIX, digest
from findings import f, signed, measure, band, per, TESTS, TASKS, rt_results, pairs_hits, ci_arm


def row(v, hot=False):
    return (
        "<tr"
        + (' class="hot"' if hot else "")
        + "><th>"
        + str(v[0])
        + "</th>"
        + "".join(f"<td>{x}</td>" for x in v[1:])
        + "</tr>"
    )


def grid(names, rows, em=None):
    head = "<thead><tr>" + "".join("<th>" + label + "</th>" for label in names) + "</tr></thead>"
    data = "".join(row(r, j == em) for j, r in enumerate(rows))
    return "<table>" + head + "<tbody>" + data + "</tbody></table>"


def title(value, note):
    return f'<div class="th"><h2>{value}</h2><span>{note}</span></div>'


def top(left, right):
    return f'<div class="top"><b>INTACT　 /　 {left}</b><span>{right}</span></div>'


def footer(desc, n):
    return f"<footer><span>{desc}</span><b>本机补充实验　 |　 P1　　 {n:02} / 02</b></footer>"


def page1(db):
    c = db["conditions"]
    main = c["novel"]
    r = main["rates"]
    e = main["effects"]
    fwd, sadl, refit, change = [e[k] for k in ("D-B", "E-D", "frozen_D-B", "frozen_change")]
    chart = []
    for j, seed in enumerate(db["seeds"] + [None]):

        def val(g):
            return f(r[g]["by_seed"][j] if seed else r[g]["mean"])

        def effect(q):
            return signed(q["by_seed"][j] if seed else q["mean"])

        chart.append(
            [
                seed or "均值",
                *[val(g) for g in "BDE"],
                effect(fwd),
                effect(sadl),
                val("frozen_B"),
                val("frozen_D"),
                effect(refit),
            ]
        )
    seeds = grid(["种子", "B", "D", "E", "D − B", "E − D", "冻结 B", "冻结 D", "重训 D − B"], chart, 3)
    cols = ("B", "D", "BD", "BD_lin", "DB", "DB_lin", "frozen_B", "frozen_D")
    pairs = grid(
        ["条件", "B/B", "D/D", "B/D", "对齐后", "D/B", "对齐后", "冻结 B", "冻结 D"],
        [[TESTS[t], *[f(c[t]["rates"][g]["mean"]) for g in cols]] for t in SIX],
        0,
    )
    precision = read(OUT / "precision_pair.json")
    assert precision["seeds"] == db["seeds"] and abs(precision["joint"]["mean"] - fwd["mean"]) < 1e-8
    recovery = main["recovery"]
    same = read(OUT / "recovery.json")["conditions"]["novel"]
    baseline = read(OUT / "ridge_control.json")["results"]
    assert all(baseline[g]["native"]["hits"] == r[g]["hits"] for g in "BD")
    k = read(OUT / "training.json")
    assert k["distinct_joint_init"] == k["distinct_actor_init"] == k["distinct_orders"] == 3
    if fwd["minimum"] > 0:
        headline = "只在训练时预测未来，推 T 的成功率仍有提升"
    else:
        headline = "训练时预测未来，能否稳定改善推 T 控制？"
    if sadl["minimum"] > 0:
        decision = "主条件下三次训练都支持保留 SADL。"
    elif sadl["maximum"] < 0:
        decision = "优先选 D。三个种子中，E 都低于 D。"
    else:
        decision = "SADL 在三次训练中方向不一致，暂不作为默认项。"
    if refit["minimum"] > 0 and refit["lo"] > 0:
        reuse = "D 的优势能随视觉特征迁移到新的控制器。"
    elif refit["maximum"] < 0 and refit["hi"] < 0:
        reuse = "重新学习控制时，B 来源的特征反而占优。"
    else:
        reuse = "尚不能确认 D 的优势随视觉特征稳定迁移。"
    if change["hi"] < 0:
        reuse += "差距缩小也符合联合训练中视觉与控制共同适应的解释。"
    stable = "三个种子均有提升，" if fwd["minimum"] > 0 else ""
    a = read(OUT / "push.json")["totals"]
    assert a["prediction_calls"] == 0 and a["max_replay_error"] < 1e-7
    return f"""
    <section class="page"><main>
    {top("PushT　/　视觉与控制", "RTX 4070 Ti SUPER　 ·　 三个配对训练种子")}
    <h1>{headline}</h1>
    <div class="band"><span class="big">{measure(fwd)}<i>个百分点</i></span>
    <p>留出起点上，加入 Forward 后，成功率从 <b>{per(r["B"]["mean"])}</b> 变为 <b>{per(r["D"]["mean"])}</b>。{stable}配对场景的 95% 区间为 {band(fwd)} 个百分点。</p></div>
    <p>B、D、E 都保留 Goal、SIGReg 和 Local。D 比 B 多 Forward，E 再加 SADL。每个种子内共享初始化和数据顺序。3072 沿用云端权重，3073、3074 在本机训练。全部在同一台式机复评，每 5 步读图，不调用预测器。</p>
    {title("换种子、丢掉原控制器，优势还在吗", "成功率用 %，差值用百分点　·　每格 1,818 回合")}
    {seeds}
    <p class="small">冻结列固定对应的 ViT 和 Projector，包含 BatchNorm 参数与运行统计。两侧从同一份新 Actor 起步，按同一顺序训练 5,623 步。关闭 Forward 和 SADL。训练特征用 CPU 混合精度提取。改用 GPU 全精度提取后，D 仍领先 {f(precision["fp32"]["mean"])} 个百分点。</p>
    <div class="twocol">
    <article><h3>Forward 的独立贡献</h3><p>冻结后差值为 <b>{measure(refit)}</b>，区间 {band(refit)}。与联合训练相比，差距变化 {measure(change)} 个百分点。{reuse}</p></article>
    <article><h3>SADL 是否值得保留</h3><p>{decision}平均差 {measure(sadl)}，区间 {band(sadl)}。清空历史后为 {measure(c["cold"]["effects"]["E-D"])}，远目标为 {measure(c["far"]["effects"]["E-D"])} 个百分点。</p></article>
    </div>
    {title("双向交换与线性对齐", "左为 Encoder，右为 Actor　·　三个训练种子的平均成功率，%")}
    {pairs}
    <p class="small">B/D 表示 B 的视觉特征交给 D 的共享 Transformer、动作编码器和动作头。当前图与目标图统一使用左侧 Encoder。对齐仅用训练集 60,600 对同帧特征拟合 192 × 192 线性映射。直接交换和对齐均未微调模型。</p>
    <div class="call"><p><strong>直换检验接口兼容性。</strong> 在留出起点上，B/D、D/B 对齐后分别收回原配差距的 {f(100 * recovery["BD"], 1)}% 和 {f(100 * recovery["DB"], 1)}%。若只看原配成功、直换失败的回合，分别有 {f(same["BD"]["total"]["same_pct"], 1)}% 和 {f(same["DB"]["total"]["same_pct"], 1)}% 重新成功。表征能否复用要结合冻结重训判断。</p></div>
    <p class="mids"><b>形状改变后</b>　标准 T、短 T、L 形的 D − B 分别为 {"、".join(measure(c[t]["effects"]["D-B"]) for t in ("standard", "short", "elbow"))} 个百分点。重训后，短 T 和 L 形的优势分别缩小了 {f(-c["short"]["effects"]["frozen_change"]["mean"])} 和 {f(-c["elbow"]["effects"]["frozen_change"]["mean"])} 个百分点。结果支持形状泛化，跨任务迁移仍需单独验证。</p>
    <p class="small">留出 18 个完整初始姿态组，每组 101 例。主测试提供前 5 步动作历史，目标图在 25 步后，远目标在 50 步后。三种几何形状共用 600 个起点，初始历史为零。最多执行 50 步，联合位置误差小于 20 像素且角度误差小于 20° 算成功。</p>
    </main>{footer(f"复验了 {a['trials']:,} 次闭环，逐步物理重放最大状态偏差 {a['max_replay_error']:.2g}。预测器调用 {a['prediction_calls']} 次。", 1)}</section>"""


def images(database, task):
    item = next(r for r in database if r["task"] == task and r["tag"] == "start")
    assert item["training_seed"] == 3072 and item["index"] == 0 and item["split"] == "test"
    a, b = (item["models"][k]["frames"] for k in ("B", "D"))
    assert a[0] == b[0] and min(len(a), len(b)) > 12
    pics = [("起始图", a[0]), ("B · 60 步", a[12]), ("D · 60 步", b[12]), ("目标模板", item["goal"])]
    return (
        '<div class="strips"><h3>'
        + TASKS[task]
        + f"　<small>场景 {item['scene']}</small></h3>"
        + "".join(f'<div><img alt="{label}" src="{url}"><label>{label}</label></div>' for label, url in pics)
        + "</div>"
    )


def page2(db, c):
    q = db["conditions"]["novel"]
    fact = q["factorial"]
    h = q["effects"]["h_D-B"]
    strong = [k for k in ("FL", "FS", "LS", "FLS") if fact[k]["sim_low"] > 0]
    words = {"F": "Forward", "L": "Local", "S": "SADL"}
    if len(strong) == 0:
        interaction = "未检出明确的正协同。"
    else:
        names = "、".join(" × ".join(words[x] for x in k) for k in strong)
        interaction = f"{names} 有正协同证据。"
    lines = []
    guides = []
    for task, tag in TASKS.items():
        raw = c[task]["test"]["metrics"]
        a = raw["success"]
        lines.append(
            [
                tag,
                *[pairs_hits(a, k) for k in "BD"],
                *[per(a["rates"][k]["mean"]) for k in "BD"],
                measure(a["effects"]["D-B"]),
                ci_arm(a),
            ]
        )
        z = c[task]["guided"]["summary"]["success"]
        p = z["paired"]
        guides.append(
            [
                tag + " · 修正",
                per(z["reference_rate"]),
                *[per(p["rates"][k]["mean"]) for k in "BD"],
                measure(p["effects"]["D-B"]),
                *[per(raw["grasp"]["rates"][k]["mean"]) for k in "BD"],
            ]
        )
    main = grid(["从初态开始", "B 成功次数", "D 成功次数", "B 均值", "D 均值", "D − B", "95% 区间"], lines)
    mods = grid(["辅助实验", "平均轨迹", "B 修正", "D 修正", "修正 D − B", "原 B 抬升", "原 D 抬升"], guides)
    # Final interpretation is checked against all individual seeds and sparse-event flags.
    evidence = [a["test"]["metrics"]["success"] for a in c.values()]
    confident = all(m["effects"]["D-B"]["lo"] > 0 and m["effects"]["D-B"]["minimum"] > 0 for m in evidence)
    ceiling = any("upper_any_scene_95" in m for m in evidence)
    if confident:
        rtline = "两项三维任务的配对差均为正。"
    else:
        rtline = "目前无法确认 Forward 在两项三维抓取中都能稳定提高成功率。"
    if ceiling:
        rtline += "全零时，同一场景至少有一个模型成功的单侧 95% 上限为 5.82%。"
    if sum(sum(r["hits"]) for r in c["adjust_bottle"]["test"]["metrics"]["success"]["rates"].values()) == 1:
        rtline = "滚筒的三个配对差方向不一致。调瓶只有一次达到环境目标，未同时满足闭爪、触物和抬升 2 cm。两项任务都没有稳定复现 PushT 的收益。"
    else:
        rtline += "任务与样本规模均不同，不能把三维结果单独归因于维度。"
    still = c["grab_roller"].get("still")
    feedback_note = ""
    if still:
        r = still["metrics"]["success"]["updates"]
        feedback_note = f"另把当前图固定为首帧，滚筒上恢复每五步读图给 B、D 带来的变化为 {measure(r['B'])}、{measure(r['D'])} 个百分点。"
    m = read(P1 / "media/robotwin/manifest.json")
    filepath = P1 / "media/robotwin/episodes.json"
    assert m["sha256"] == digest(filepath)
    contents = read(filepath)
    p0 = read(OUT / "p0_anchor.json")
    before, after = p0["milliseconds"]
    a, b = p0["frequency"]["success"]
    y = read(OUT / "readout.json")
    assert y["seeds"] == db["seeds"]
    e = y["summary"]["response_z"]
    now = y["summary"]["z_now"]
    z5 = y["summary"]["hist_z_5"]
    z25 = y["summary"]["hist_z_25"]
    return f"""<section class="page rt"><main>
    {top("RoboTwin　/　证据边界", "两项独立训练任务　 ·　 ALOHA 双臂仿真")}
    <h1>三维抓取也能从 Forward 获益吗？</h1>
    <p>{rtline}</p>
    <div class="visual">{images(contents, "adjust_bottle")}{images(contents, "grab_roller")}</div>
    <p class="small">上图取自每个任务的第一个正式场景，训练种子 3072。画面是仿真相机实际观测。模型根据初始图像检索训练集中的目标模板，接收当前 RGB、目标 RGB 和上一块自身指令，最多执行 400 个关节指令。</p>
    {title("主结果　/　从初始姿态独立完成", "依次为 3072、3073、3074　·　每项每种子 50 场景")}
    {main}
    <p class="small">调瓶、抓滚筒分别用 39、40 条可复现成功的训练示范。任务内三对模型分别从同一初始化与数据顺序训练，各 1,600 次更新。沿用 RoboTwin 成功函数。每 5 步读图，单相机、CPU 渲染，无预测器。{feedback_note}</p>
    {title("有训练轨迹辅助时", "均值轨迹只用训练数据　·　仍在同一批 50 个场景测试")}
    {mods}
    <p class="small">两组重新学习相对平均轨迹的修正量，额外获得时间信息。应和平均轨迹本身比较。最后两列单列主实验闭爪触物并抬升至少 2 cm 的比例，不能代替任务成功率。</p>
    <div class="rule"></div>
    {title("回到 PushT　/　表征、协同与反馈", "配对区间固定训练种子，按场景整组重采样 20,000 次")}
    <div class="twocol narrow">
    <article><h3>视觉输出 Z 能读出什么</h3>
    <p>从 Z 预测相反指令引起的物块响应，R² 从 <b>{f(e["B"]["mean"], 3)}</b> 变为 <b>{f(e["D"]["mean"], 3)}</b>，差值区间 {band(e["D-B"], 3)}。当前姿态的 R² 变化为 {measure(now["D-B"], n=3)}。加入历史后预测 5、25 步示范位移，差值为 {measure(z5["D-B"], n=3)}、{measure(z25["D-B"], n=3)}。</p>
    <p>只冻结 ViT、重训投影层和 Actor 时，D − B 为 {measure(h)} 个百分点。单项读出无法证明控制器实际依赖哪一类信息。</p></article>
    <article><h3>三项训练目标相互增强吗</h3>
    <p>八组等权比较，Forward、Local、SADL 主效应依次为 <b>{"、".join(signed(fact[k]["effect"]) for k in "FLS")}</b> 个百分点。按七项同时区间，{interaction}</p>
    <p>Forward × Local 为 {signed(fact["FL"]["effect"])}，同时区间 {band(fact["FL"], 1, "sim_low", "sim_high")}。三阶交互为 {signed(fact["FLS"]["effect"])}，区间 {band(fact["FLS"], 1, "sim_low", "sim_high")}。区间只反映场景抽样，未覆盖重新训练的波动。</p></article></div>
    <div class="call sand"><p><strong>推理时需要预测吗？</strong> 在这套每 5 步读图的控制中可以省去预测。P0 另做了两项检查。固定读图间隔、仅算首块后，300 回合的实际动作完全相同，中位耗时从 {f(before)} 降至 {f(after)} ms。另一套模型把读图间隔从 25 步改为 5 步，成功次数由 {a} 增至 {b}，共 300 回合。两次检查条件不同，尚不能量化频繁观察替代未来预测的程度。</p></div>
    </main>
    {footer("公开 SADL 实现，PushT 约 896 万训练参数。尚未验证 18M 版本、真实机械臂或跨任务零样本迁移。", 2)}
    </section>"""


def main(dest):
    db = read(OUT / "statistics.json")
    assert db["seeds"] == SEEDS and len(db["conditions"]["novel"]["rates"]) == 16
    c = rt_results(SEEDS)
    assert all("guided" in v for v in c.values())
    result = page1(db) + page2(db, c)
    text = (
        '<!DOCTYPE html><html lang="zh-Hans"><meta charset="utf-8"><title>INTACT　|　本机配对实验</title><style>'
        + (HERE / "paper.css").read_text()
        + "</style><body>"
        + result
        + "</body></html>"
    )
    assert "<section" in text and text.count("<section") == 2
    dest.write_text(text, encoding="utf8")
    print(dest, dest.stat().st_size, digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
