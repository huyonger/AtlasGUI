"""Deterministic generator for standalone synthetic assets used by AtlasGUI per-task overlays.

Generates completely original, zero-benchmark-overlap assets into a target directory (default: `./atlas_assets`):
  - 4 multi-page technical reports (9 pages each: dense architecture prose, multi-column benchmark tables,
    scaling ablations, and 36-54 original Core Contributors / Contributors)
  - 2 two-page commercial invoices (Page 1 line items & totals, Page 2 payment/late-fee/discount terms)
  - 4 whiteboard PNG images (on-call contacts & shift alarm schedules for Mattermost visual tasks)
  - 12 variable-line-length audit logs (17-44 lines each, preventing byte-size estimation shortcuts)

Usage:
    python -m atlasgui.env.gen_assets --out-dir ./atlas_assets
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image, ImageDraw, ImageFont

FIRST_NAMES = [
    "Aarav", "Beatrice", "Caleb", "Dalia", "Elias", "Farah", "Gideon", "Hana",
    "Ibrahim", "Jolene", "Kenji", "Leila", "Mateo", "Nadia", "Omar", "Priya",
    "Quentin", "Rina", "Soren", "Talia", "Umar", "Valerie", "Willem", "Ximena",
    "Yael", "Zane", "Amina", "Bram", "Camila", "Darius", "Eleni", "Fabian",
    "Greta", "Haruto", "Ines", "Jonas", "Klara", "Lukas", "Mei-Ling", "Nikolai",
    "Orla", "Pavel", "Qian", "Rafael", "Sana", "Tariq", "Uma", "Viktor",
    "Wanda", "Xiao", "Yusuf", "Zoya", "Adrian", "Bianca", "Cyrus", "Delia",
    "Emil", "Fiona", "Gavin", "Heidi", "Ivan", "Jun", "Kiran", "Lina",
]
LAST_NAMES = [
    "Alvarez", "Bergstrom", "Choudhury", "Delgado", "Eriksson", "Fujimoto",
    "Ghosh", "Haddad", "Iwasaki", "Janssen", "Kowalski", "Lindholm",
    "Morales", "Nakamura", "Okafor", "Petrov", "Quintero", "Richter",
    "Sato", "Takahashi", "Ueda", "Vargas", "Wagner", "Xu-Chen",
    "Yamamoto", "Ziegler", "Abbas", "Bauer", "Costa", "Dubois",
    "Esposito", "Fischer", "Gruber", "Holm", "Iqbal", "Jensen",
    "Keller", "Lombardi", "Mendez", "Novak", "Ortega", "Pinto",
    "Ramos", "Schmid", "Tanaka", "Uribe", "Vogel", "Weber",
]

PAPERS = [
    {
        "slug": "helios_m2_report", "filename": "helios_m2_report.pdf",
        "title": "Helios-M2: Unified Audio-Visual-Text Foundation Model",
        "team": "Helios Research Group", "version": "v2.1 (2026)",
        "arch_section": "2.3 Visual Front-End", "vision_encoder_name": "ViT-L-Helios",
        "vision_params_m": 412, "audio_encoder_name": "Conformer-H2", "audio_params_m": 286,
        "context_k": 192, "table_a_num": 4,
        "table_a_title": "Table 4: Text-to-Text evaluation of Helios-M2-Reasoner against baselines.",
        "table_a_benchmarks": [
            ("General", "OpenQA-Pro", 86.4, 83.1), ("General", "SciFact-XL", 79.2, 76.5),
            ("General", "WikiReason", 84.7, 81.9), ("Reasoning", "LogicGrid-26", 74.5, 70.2),
            ("Reasoning", "OlympiadCalc", 68.9, 64.3), ("Code", "RepoBench-Lite", 77.6, 73.8),
            ("Code", "PolyCode-v2", 81.3, 78.4), ("Alignment", "FollowEval", 88.1, 85.0),
            ("Alignment", "StyleArena", 62.4, 59.7), ("Agent", "ToolFlow-v3", 71.8, 67.4),
            ("Multilingual", "EuroBench", 75.0, 71.6),
        ],
        "table_b_num": 9,
        "table_b_title": "Table 9: Ablation of Helios-M2-16B vs Helios-M2-8B across reasoning suites.",
        "table_b_rows": [("MathComp-26", 76.4, 71.8), ("ProofBench", 69.5, 64.2), ("CodeTrace", 82.1, 78.6), ("ChartLogic", 73.9, 68.4)],
        "core_count": 42, "other_count": 38, "seed": 101,
    },
    {
        "slug": "stratos_v4_paper", "filename": "stratos_v4_paper.pdf",
        "title": "Stratos-V4: Sparse Mixture-of-Experts for Long-Horizon Reasoning",
        "team": "Stratos Lab", "version": "Technical Report (2026)",
        "arch_section": "2.2 Multimodal Perception", "vision_encoder_name": "SigViT-S4",
        "vision_params_m": 618, "audio_encoder_name": "WaveFormer-V4", "audio_params_m": 315,
        "context_k": 256, "table_a_num": 5,
        "table_a_title": "Table 5: Text-to-Text benchmarks used to evaluate Stratos-V4-Think.",
        "table_a_benchmarks": [
            ("General", "WorldKnow-26", 89.2, 86.0), ("General", "GradSci-QA", 74.8, 71.1),
            ("Reasoning", "TheoremEval", 71.3, 66.5), ("Reasoning", "PuzzleChain", 78.9, 74.0),
            ("Reasoning", "QuantBench", 69.4, 65.2), ("Code", "PatchGen-26", 75.6, 70.9),
            ("Code", "UnitTest-XL", 80.2, 76.8), ("Alignment", "ConstraintIF", 87.5, 83.4),
            ("Alignment", "DraftBench", 84.1, 80.9), ("Alignment", "ClarityArena", 61.7, 58.3),
            ("Agent", "APIPlanner", 73.2, 68.7), ("Agent", "BrowserOps", 66.8, 62.1),
            ("Multilingual", "GlobalIF", 77.4, 73.5), ("Multilingual", "CrossMath", 64.9, 60.2),
        ],
        "table_b_num": 11,
        "table_b_title": "Table 11: Comparison of Stratos-V4-32B vs Stratos-V4-12B on core suites.",
        "table_b_rows": [("TheoremEval", 71.3, 65.9), ("QuantBench", 69.4, 63.1), ("PatchGen-26", 75.6, 71.2), ("APIPlanner", 73.2, 67.8)],
        "core_count": 54, "other_count": 46, "seed": 202,
    },
    {
        "slug": "veridian_omni_tech", "filename": "veridian_omni_tech.pdf",
        "title": "Veridian-Omni: Real-Time Speech, Vision, and Document Agents",
        "team": "Veridian AI", "version": "Report 2026-08",
        "arch_section": "2.4 Vision & Document Encoder", "vision_encoder_name": "DocViT-Veridian",
        "vision_params_m": 475, "audio_encoder_name": "StreamAudio-V2", "audio_params_m": 240,
        "context_k": 128, "table_a_num": 3,
        "table_a_title": "Table 3: Text-to-Text evaluation suite for Veridian-Omni-Pro.",
        "table_a_benchmarks": [
            ("General", "FactCheck-Pro", 85.1, 82.3), ("General", "DomainQA-26", 78.6, 75.0),
            ("Reasoning", "StepMath-26", 72.4, 68.1), ("Reasoning", "DeductBench", 76.2, 71.9),
            ("Code", "ScriptEval", 83.0, 79.5), ("Alignment", "RuleFollow", 86.7, 83.2),
            ("Alignment", "ProseJudge", 81.4, 77.8), ("Agent", "ShellFlow", 69.5, 65.4),
            ("Multilingual", "PolyReason", 70.8, 66.9),
        ],
        "table_b_num": 8,
        "table_b_title": "Table 8: Post-training scaling for Veridian-Omni-24B vs Veridian-Omni-9B.",
        "table_b_rows": [("StepMath-26", 72.4, 66.7), ("DeductBench", 76.2, 70.8), ("ScriptEval", 83.0, 79.1), ("ShellFlow", 69.5, 63.4)],
        "core_count": 36, "other_count": 34, "seed": 303,
    },
    {
        "slug": "orion_vl3_paper", "filename": "orion_vl3_paper.pdf",
        "title": "Orion-VL3: High-Resolution Visual Grounding and Table Reasoning",
        "team": "Orion Multimodal Collective", "version": "Preprint 2026",
        "arch_section": "2.3 High-Res Vision Backbone", "vision_encoder_name": "TileViT-Orion3",
        "vision_params_m": 528, "audio_encoder_name": "None", "audio_params_m": 0,
        "context_k": 320, "table_a_num": 6,
        "table_a_title": "Table 6: Text-to-Text reasoning benchmarks for Orion-VL3-Thinking.",
        "table_a_benchmarks": [
            ("General", "AcademicQA", 88.3, 85.4), ("General", "STEM-Core", 80.7, 77.2),
            ("Reasoning", "FormalProof", 67.8, 62.9), ("Reasoning", "Combinatorics26", 73.1, 68.5),
            ("Code", "AlgoBench-v4", 79.4, 75.8), ("Code", "DebugSuite", 74.2, 70.1),
            ("Alignment", "StrictFormat", 90.2, 87.6), ("Alignment", "LongWrite", 82.9, 79.3),
            ("Alignment", "EvalArena-v3", 64.5, 60.8), ("Agent", "WorkflowEval", 75.1, 70.4),
            ("Multilingual", "MultiSci-QA", 76.8, 72.9), ("Multilingual", "LinguaMath", 68.3, 64.1),
            ("Multilingual", "TransBench", 79.0, 75.2),
        ],
        "table_b_num": 10,
        "table_b_title": "Table 10: Dense vs MoE scores of Orion-VL3-40B vs Orion-VL3-14B.",
        "table_b_rows": [("FormalProof", 67.8, 61.4), ("Combinatorics26", 73.1, 67.6), ("AlgoBench-v4", 79.4, 74.9), ("WorkflowEval", 75.1, 69.3)],
        "core_count": 48, "other_count": 42, "seed": 404,
    },
]

INVOICES = [
    {
        "filename": "nordic_cloud_inv_2026.pdf", "vendor": "Nordic Cloud Systems AB",
        "client": "Meridian BioLabs Inc.", "inv_no": "INV-2026-NCS-418",
        "contract_ref": "CTR-2026-NORD-882", "subtotal": 48000.00, "vat_pct": 15,
        "late_rate_pct_per_month": 2.0, "early_discount_pct": 3.0, "early_days": 10, "net_days": 30,
        "items": [
            ("GPU Cluster Reservation (Q1)", "240 Hours", "$120.00", "$28,800.00"),
            ("Distributed Storage Tier", "12 Months", "$800.00", "$9,600.00"),
            ("Security Audit & Penetration Test", "1 Package", "$6,400.00", "$6,400.00"),
            ("Dedicated Support Retainer", "4 Months", "$800.00", "$3,200.00"),
        ],
    },
    {
        "filename": "solaris_data_inv_2026.pdf", "vendor": "Solaris Data Engineering GmbH",
        "client": "Cobalt Robotics Ltd.", "inv_no": "INV-2026-SDE-709",
        "contract_ref": "CTR-2026-SOL-314", "subtotal": 64000.00, "vat_pct": 10,
        "late_rate_pct_per_month": 1.8, "early_discount_pct": 2.5, "early_days": 14, "net_days": 45,
        "items": [
            ("Streaming Pipeline Architecture", "160 Hours", "$175.00", "$28,000.00"),
            ("Vector Index Optimization", "120 Hours", "$150.00", "$18,000.00"),
            ("Edge Telemetry Firmware Bridge", "80 Hours", "$160.00", "$12,800.00"),
            ("Production Cutover & Training", "1 Setup", "$5,200.00", "$5,200.00"),
        ],
    },
]

WHITEBOARDS = [
    {"filename": "wb_oncall_alpha.png", "title": "NIGHT OPS CONTACTS",
     "lines": ["Lead Engineer: 555-3104", "DB On-Call: 555-3208", "Standup Check-in: 07:30 AM", "Backup Window: 10:15 PM"]},
    {"filename": "wb_release_beta.png", "title": "RELEASE FREEZE BOARD",
     "lines": ["Release Manager: 555-4410", "QA Hotline: 555-4490", "Canary Rollout: 09:15 AM", "Postmortem Sync: 06:45 PM"]},
    {"filename": "wb_datacenter_gamma.png", "title": "DATACENTER DRILL",
     "lines": ["Site Warden: 555-6112", "Power Desk: 555-6224", "Generator Test: 06:20 AM", "Failover Check: 09:40 PM"]},
    {"filename": "wb_security_delta.png", "title": "SOC RESPONSE CARD",
     "lines": ["Incident Lead: 555-7315", "Network Ops: 555-7425", "Key Rotation: 08:10 AM", "Audit Export: 11:05 PM"]},
]

LOG_LINE_COUNTS = [17, 21, 24, 27, 31, 34, 37, 41, 44, 19, 33, 26]


def _make_names(seed: int, n_core: int, n_other: int) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    pool = [f"{fn} {ln}" for fn in FIRST_NAMES for ln in LAST_NAMES]
    rng.shuffle(pool)
    return sorted(pool[:n_core]), sorted(pool[n_core : n_core + n_other])


def _add_page(pdf: PdfPages, page_num: int, draw_fn) -> None:
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    draw_fn(ax)
    ax.text(0.5, 0.035, str(page_num), ha="center", va="center", fontsize=9, color="#444444")
    pdf.savefig(fig)
    plt.close(fig)


def generate_all_assets(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    filler = (
        "Modern multimodal foundation models benefit from unified tokenizers, balanced cross-modal "
        "curriculum scheduling, and high-throughput reinforcement learning pipelines. Throughout our "
        "experiments, we enforce deterministic evaluation protocols, fixed prompt templates, and "
        "strict decontamination against public benchmark suites."
    )
    for spec in PAPERS:
        core_names, other_names = _make_names(spec["seed"], spec["core_count"], spec["other_count"])
        with PdfPages(out_dir / spec["filename"]) as pdf:
            _add_page(pdf, 1, lambda ax, s=spec: (
                ax.text(0.5, 0.87, s["title"], ha="center", va="top", fontsize=15, fontweight="bold", wrap=True),
                ax.text(0.5, 0.80, f"{s['team']}  |  {s['version']}", ha="center", va="top", fontsize=11, color="#333333"),
                ax.text(0.5, 0.72, "Abstract", ha="center", va="top", fontsize=12, fontweight="bold"),
                ax.text(0.11, 0.68, f"We introduce {s['title'].split(':')[0]}, supporting native contexts up to {s['context_k']}K tokens with a {s['vision_encoder_name']} visual front-end.", ha="left", va="top", fontsize=10, linespacing=1.45, wrap=True),
                ax.text(0.11, 0.44, "1  Introduction", ha="left", va="top", fontsize=12, fontweight="bold"),
                ax.text(0.11, 0.40, filler + "\n\n" + filler, ha="left", va="top", fontsize=9.5, linespacing=1.45, wrap=True),
            ))
            _add_page(pdf, 2, lambda ax: (
                ax.text(0.11, 0.91, "2  Model Architecture", ha="left", va="top", fontsize=13, fontweight="bold"),
                ax.text(0.11, 0.84, (filler + "\n\n") * 2, ha="left", va="top", fontsize=9.5, linespacing=1.45, wrap=True),
            ))
            audio_txt = (f"For speech streams we integrate {spec['audio_encoder_name']} with approximately {spec['audio_params_m']} million parameters. "
                         if spec["audio_params_m"] > 0 else "This model focuses strictly on vision-language inputs. ")
            body3 = f"{audio_txt}For visual understanding we employ the {spec['vision_encoder_name']} vision encoder with approximately {spec['vision_params_m']} million parameters into the {spec['context_k']}K-token backbone."
            _add_page(pdf, 3, lambda ax, s=spec, b=body3: (
                ax.text(0.11, 0.91, s["arch_section"], ha="left", va="top", fontsize=12, fontweight="bold"),
                ax.text(0.11, 0.85, b, ha="left", va="top", fontsize=9.8, linespacing=1.5, wrap=True),
            ))
            for pno, stitle in [(4, "3  Pre-training"), (5, "3.2  Long-Context"), (6, "4  Post-training")]:
                _add_page(pdf, pno, lambda ax, t=stitle: (
                    ax.text(0.11, 0.91, t, ha="left", va="top", fontsize=12, fontweight="bold"),
                    ax.text(0.11, 0.85, (filler + "\n\n") * 3, ha="left", va="top", fontsize=9.5, linespacing=1.45, wrap=True),
                ))
            def p7(ax, s=spec):
                ax.text(0.11, 0.92, "5  Experimental Evaluation", ha="left", va="top", fontsize=13, fontweight="bold")
                ax.text(0.11, 0.84, s["table_a_title"], ha="left", va="top", fontsize=9.5, fontweight="bold")
                y = 0.78
                for cat, bn, v1, v2 in s["table_a_benchmarks"]:
                    ax.text(0.12, y, cat, fontsize=8.3); ax.text(0.32, y, bn, fontsize=8.3)
                    ax.text(0.62, y, f"{v1:.1f}", fontsize=8.3, ha="right", fontweight="bold")
                    ax.text(0.84, y, f"{v2:.1f}", fontsize=8.3, ha="right")
                    y -= 0.030
            _add_page(pdf, 7, p7)
            def p8(ax, s=spec):
                ax.text(0.11, 0.91, "5.2  Model Scaling Comparison", ha="left", va="top", fontsize=11, fontweight="bold")
                ax.text(0.11, 0.86, s["table_b_title"], ha="left", va="top", fontsize=9.5, fontweight="bold")
                y = 0.78
                for bn, v1, v2 in s["table_b_rows"]:
                    ax.text(0.14, y, bn, fontsize=9); ax.text(0.58, y, f"{v1:.1f}", fontsize=9, ha="right", fontweight="bold")
                    ax.text(0.84, y, f"{v2:.1f}", fontsize=9, ha="right")
                    y -= 0.038
            _add_page(pdf, 8, p8)
            _add_page(pdf, 9, lambda ax, cn=core_names, on=other_names: (
                ax.text(0.11, 0.91, "6  Conclusion", ha="left", va="top", fontsize=12, fontweight="bold"),
                ax.text(0.11, 0.85, filler, ha="left", va="top", fontsize=9.2, linespacing=1.4, wrap=True),
                ax.text(0.11, 0.67, "7  Authors", ha="left", va="top", fontsize=12, fontweight="bold"),
                ax.text(0.11, 0.62, "Core Contributors: " + ", ".join(cn), ha="left", va="top", fontsize=8.3, linespacing=1.45, wrap=True),
                ax.text(0.11, 0.34, "Contributors: " + ", ".join(on), ha="left", va="top", fontsize=8.3, linespacing=1.45, wrap=True),
            ))

    for spec in INVOICES:
        vat = round(spec["subtotal"] * spec["vat_pct"] / 100.0, 2)
        total = round(spec["subtotal"] + vat, 2)
        with PdfPages(out_dir / spec["filename"]) as pdf:
            def ip1(ax, s=spec, v=vat, tot=total):
                ax.text(0.5, 0.92, "COMMERCIAL INVOICE", ha="center", va="top", fontsize=16, fontweight="bold")
                ax.text(0.11, 0.85, f"Vendor: {s['vendor']}\nInvoice No: {s['inv_no']}\nContract Ref: {s['contract_ref']}", fontsize=10, va="top")
                ax.text(0.55, 0.85, f"Bill To: {s['client']}\nPayment Due: {s['net_days']} days net", fontsize=10, va="top")
                y = 0.68
                for desc, qty, unit, amt in s["items"]:
                    ax.text(0.12, y, desc, fontsize=9.5); ax.text(0.54, y, qty, fontsize=9.5)
                    ax.text(0.72, y, unit, fontsize=9.5, ha="right"); ax.text(0.88, y, amt, fontsize=9.5, ha="right")
                    y -= 0.045
                ax.text(0.88, y - 0.04, f"Subtotal: ${s['subtotal']:,.2f}\nVAT ({s['vat_pct']}%): ${v:,.2f}\nTotal Amount Due: ${tot:,.2f}", fontsize=10.5, ha="right", va="top", fontweight="bold")
            _add_page(pdf, 1, ip1)
            terms = (
                f"1. Standard payment is due within {spec['net_days']} calendar days.\n\n"
                f"2. Early Payment Discount: {spec['early_discount_pct']:.1f}% off if settled within {spec['early_days']} days.\n\n"
                f"3. Late Payment Interest: {spec['late_rate_pct_per_month']:.1f}% per 30-day month (prorated daily).\n\n"
                f"4. Contract Reference: {spec['contract_ref']}."
            )
            _add_page(pdf, 2, lambda ax, t=terms: (
                ax.text(0.11, 0.90, "Page 2 — Payment Terms & Conditions", fontsize=13, fontweight="bold", va="top"),
                ax.text(0.11, 0.82, t, fontsize=10.5, va="top", linespacing=1.55, wrap=True),
            ))

    for wb in WHITEBOARDS:
        im = Image.new("RGB", (900, 520), (248, 250, 252))
        draw = ImageDraw.Draw(im)
        draw.rectangle([16, 16, 884, 504], outline=(30, 64, 175), width=6)
        f_title = ImageFont.load_default()
        f_body = ImageFont.load_default()
        for font_name, sz, attr in [("arialbd.ttf", 44, "t"), ("arial.ttf", 36, "b")]:
            try:
                f = ImageFont.truetype(font_name, sz)
                if attr == "t": f_title = f
                else: f_body = f
            except Exception:
                pass
        draw.text((54, 48), wb["title"], fill=(15, 23, 42), font=f_title)
        draw.line([(54, 112), (846, 112)], fill=(59, 130, 246), width=4)
        y = 148
        for line in wb["lines"]:
            draw.text((60, y), line, fill=(30, 41, 59), font=f_body)
            y += 82
        im.save(out_dir / wb["filename"])

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    for j, lc in enumerate(LOG_LINE_COUNTS):
        rng = random.Random(9100 + j)
        lines = [f"[{j+1:02d}-{k+1:02d}] node-{rng.randint(10,99)} status={'OK' if k%3 else 'WARN_RETRY_BACKOFF'} msg={'x'*rng.randint(4,22)}" for k in range(lc)]
        (logs_dir / f"audit_log_{j+1:02d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="./atlas_assets")
    args = ap.parse_args()
    out = Path(args.out_dir)
    generate_all_assets(out)
    print(f"Generated standalone AtlasGUI overlay assets in {out}")


if __name__ == "__main__":
    main()
