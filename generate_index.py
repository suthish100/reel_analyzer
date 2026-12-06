"""
generate_index.py - Generates INDEX.md grouped by category and subcategory
"""

import json
from collections import defaultdict
from pathlib import Path


def build_index_md(db_path: Path, output_path: Path) -> None:
    db = json.loads(db_path.read_text(encoding="utf-8"))

    # Group by category -> subcategory -> items
    grouped = defaultdict(lambda: defaultdict(list))
    total_reels = len(db)

    for url, item in db.items():
        cat = item.get("category", "Uncategorized")
        sub = item.get("subcategory", "General")
        grouped[cat][sub].append(item)

    lines = [
        "# 📱 Instagram Saved Reels Index",
        "",
        f"> **Total Reels Cataloged**: {total_reels} | **Mutually Exclusive Categories**: {len(grouped)}",
        "> Automatically extracted, classified, and indexed with direct Instagram links and key takeaways.",
        "",
        "---",
        "",
        "## 📑 Table of Contents",
        ""
    ]

    # TOC
    for cat in sorted(grouped.keys()):
        total_in_cat = sum(len(items) for items in grouped[cat].values())
        anchor = cat.lower().replace(" ", "-").replace("&", "").replace(",", "").replace("--", "-")
        lines.append(f"- [{cat}](#{anchor}) *({total_in_cat} reels)*")
        for sub in sorted(grouped[cat].keys()):
            sub_count = len(grouped[cat][sub])
            sub_anchor = sub.lower().replace(" ", "-").replace("&", "").replace(",", "").replace("--", "-")
            lines.append(f"  - [{sub}](#{sub_anchor}) *({sub_count})*")

    lines.append("")
    lines.append("---")
    lines.append("")

    # Categories and Subcategories
    for cat in sorted(grouped.keys()):
        total_in_cat = sum(len(items) for items in grouped[cat].values())
        anchor = cat.lower().replace(" ", "-").replace("&", "").replace(",", "").replace("--", "-")
        lines.append(f"## {cat} ({total_in_cat} reels)")
        lines.append("")

        for sub in sorted(grouped[cat].keys()):
            items = grouped[cat][sub]
            lines.append(f"### {sub} ({len(items)})")
            lines.append("")
            lines.append("| Creator | Takeaway / Summary | Cluster / Topic | Reel Link |")
            lines.append("|---|---|---|:---:|")

            for item in sorted(items, key=lambda x: x.get("saved_date", ""), reverse=True):
                creator = item.get("uploader") or item.get("original_creator") or "creator"
                takeaway = (item.get("takeaway") or "Key insights and tips.").replace("|", "-").replace("\n", " ")
                if len(takeaway) > 130:
                    takeaway = takeaway[:127] + "..."
                cluster = item.get("topic_cluster") or "—"
                url = item.get("url", "#")
                shortcode = item.get("shortcode") or "View Reel"

                creator_link = f"[@{creator}](https://www.instagram.com/{creator}/)" if creator != "creator" else "@creator"
                lines.append(f"| {creator_link} | {takeaway} | `{cluster}` | [🔗 {shortcode}]({url}) |")

            lines.append("")

        lines.append("---")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[+] Successfully generated {output_path} with {total_reels} reels.")


if __name__ == "__main__":
    build_index_md(Path("metadata.json"), Path("INDEX.md"))
