"""
classifier.py - Hierarchical Category & Subcategory Classifier with Topic Clustering

Classifies Instagram Reels into mutually exclusive categories and subcategories,
generates concise 1-line takeaways, and clusters reels sharing identical topics.
"""

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TAXONOMY = {
    "AI Tools & Intelligent Software": {
        "description": "Artificial intelligence tools, models, coding agents, and automation workflows.",
        "subcategories": {
            "AI Content Generation": [
                "avatar", "imagegen", "text to video", "autoclip", "moomoo", "novel", "persona live",
                "voice clone", "elevenlabs", "midjourney", "suno", "runway", "pika", "kling", "luma",
                "content creation", "content generator", "flux", "generate video", "ai video", "generate image"
            ],
            "AI Coding & Agentic Workflows": [
                "claude", "subagent", "agent", "coding", "code", "github", "cursor", "openhands", "developer",
                "python", "copilot", "llm", "software", "api", "prompt", "chatgpt", "deepseek", "vibe coding",
                "dev", "fullstack", "backend", "frontend", "git", "terminal", "algorithm", "datascience"
            ],
            "General AI Utilities & Automation": [
                "ai tools", "automation", "workflow", "n8n", "zapier", "make.com", "productivity",
                "gemini", "openai", "gpt", "model", "aitools", "tech", "artificial intelligence"
            ]
        },
        "creators": [
            "baskaranbuilds.tamil", "ai_with_thiru", "ai_with_arunn", "thebotacademy.in", "codebyabi",
            "datasciencebrain", "jam.with.ai", "nodebriks_", "keerti.purswani", "grover.ai", "thinkwithimmanuel"
        ]
    },
    "Content Creation & Video Production": {
        "description": "Video editing techniques, visual effects, creator workflows, and animation.",
        "subcategories": {
            "Video Editing & Post-Production": [
                "video editing", "editing", "capcut", "premiere", "davinci", "cut", "transition", "color grading",
                "sound design", "b-roll", "pacing", "keyframes", "vfx", "after effects", "remotion", "render",
                "speed ramp", "video tips", "motion blur", "greenscreen", "audio sync"
            ],
            "3D, Motion Graphics & Visuals": [
                "3d", "scanning", "motion graphics", "blender", "animation", "visual communication",
                "photoshop", "illustrator", "render", "cgi", "graphic", "visuals"
            ],
            "Creator Strategy & Social Hooks": [
                "hook", "viral", "algorithm", "retention", "storytelling", "reels growth", "caption",
                "creator", "youtube", "views", "engagement", "build in public"
            ]
        },
        "creators": ["td_creation170", "hoodieguy98", "remotion", "editor"]
    },
    "UI/UX & Web Design": {
        "description": "User interface design, Figma workflows, web inspiration, and usability.",
        "subcategories": {
            "Figma & Design Systems": [
                "figma", "ui", "ux", "design system", "wireframe", "component", "autolayout", "prototype",
                "typography", "color palette", "figmatips"
            ],
            "Web Design & Frontend Inspiration": [
                "website", "landing page", "web design", "portfolio", "css", "html", "web_dschool",
                "dezards", "uiuxschool", "minimalist design", "hero section"
            ]
        },
        "creators": ["dezards_uxuischool", "web_dschool"]
    },
    "Business, Startups & Career Growth": {
        "description": "Startup ideas, freelancing, monetization, SEO, marketing, and professional careers.",
        "subcategories": {
            "Startup Ideas & SaaS MVPs": [
                "startup", "business", "saas", "mvp", "monetize", "micro saas", "passive income", "entrepreneur",
                "earn", "make money", "founder", "bootstrap", "business ideas"
            ],
            "Freelancing, SEO & Digital Marketing": [
                "freelance", "client", "seo", "aeo", "marketing", "leads", "sales", "agency", "pricing",
                "cold email", "service business"
            ],
            "Tech Career & Interview Prep": [
                "interview", "resume", "salary", "job", "career", "placement", "internship", "hiring", "freshers"
            ]
        },
        "creators": ["themunaaaff.co"]
    },
    "Food, Dining & Culinary Spots": {
        "description": "Street food discoveries, local cuisine, restaurant reviews, and recipes.",
        "subcategories": {
            "Madurai & Regional Street Eats": [
                "madurai", "biryani", "chicken", "mutton", "parotta", "bun parotta", "kari dosa", "street food",
                "hotel", "nonveg", "shawarma", "briyani", "thali", "taste"
            ],
            "Cafes, Bakeries & Recipes": [
                "bakery", "cake", "pastry", "coffee", "tea", "snack", "recipe", "cooking", "dessert",
                "lafayettebakery", "sweet", "cafe"
            ]
        },
        "creators": ["lafayettebakery.in", "psycho_foodieee"]
    },
    "Cinema, Movie Edits & Cinematic BGM": {
        "description": "Movie scenes, dialogue clips, fan edits, background music, and actor highlights.",
        "subcategories": {
            "Cinematic Edits & BGM Status": [
                "bgm", "edit", "song", "lyrics", "cinematic", "soundtrack", "status", "bass", "audio", "vibes"
            ],
            "Tamil Cinema & Actor Highlights": [
                "movie", "cinema", "vijay", "ajith", "kamal", "rajini", "thalapathy", "thala", "anirudh",
                "kollywood", "dialogue", "scene", "film", "flim_myself", "shinchantamil"
            ]
        },
        "creators": ["flim_myself", "shinchantamil.in"]
    },
    "Comedy, Memes & Relatable Humor": {
        "description": "Memes, comedy clips, relatable lifestyle moments, and entertaining sketches.",
        "subcategories": {
            "Tamil & Regional Comedy Clips": [
                "vadivelu", "goundamani", "senthil", "tamil comedy", "comedy clip", "scene", "funny video"
            ],
            "Relatable Everyday & Student Humor": [
                "meme", "memes", "funny", "fun", "humor", "friends", "crush", "college", "school", "exam",
                "office", "relatable", "bloopers", "roast", "mr.crush_memer", "payasam_official"
            ]
        },
        "creators": ["mr.crush_memer", "rocket_raja_memes_78", "payasam_official", "s___ee__k_", "naveen_srinivaasan"]
    },
    "Travel, Scenic Places & Nature": {
        "description": "Travel destinations, waterfalls, road trips, scenic viewpoints, and vacation itineraries.",
        "subcategories": {
            "Waterfalls & Scenic Nature": [
                "waterfall", "waterfalls", "nature", "hills", "viewpoint", "forest", "kodaikanal", "ooty",
                "munnar", "kerala", "river", "mountain"
            ],
            "Road Trips & Travel Guides": [
                "travel", "trip", "tour", "resort", "explore", "vlog", "itinerary", "stay", "ride",
                "budget trip", "destination", "wanderlust", "rahul_oda_travel", "_the__exxplorer_"
            ]
        },
        "creators": ["rahul_oda_travel", "_the__exxplorer_"]
    },
    "Mindset, Relationships & Life Lessons": {
        "description": "Personal growth, motivation, relationship insights, and emotional reflections.",
        "subcategories": {
            "Motivation & Personal Growth": [
                "motivation", "mindset", "success", "discipline", "habit", "focus", "quote", "quotes",
                "rules", "lessons", "wisdom", "stoic", "life", "inspiration"
            ],
            "Love, Relationships & Emotions": [
                "love", "relationship", "breakup", "heart", "pain", "feelings", "alone", "emotional",
                "sad", "couple", "trust", "one sided", "kadhall", "kavithai"
            ]
        },
        "creators": ["be_like_shiva._", "snehajillu_06", "skammuu", "ammuu_kuttyy"]
    }
}


# --- TOPIC CLUSTER SIGNATURES ---
TOPIC_CLUSTERS = {
    "Claude & AI Subagents": ["claude", "subagent", "token usage", "anthropic", "agentic"],
    "Remotion & React Video Automation": ["remotion", "react video", "autoclip", "programmatic video"],
    "OpenHands & AI Coding Assistants": ["openhands", "coding agent", "cursor", "vibe coding"],
    "AI Avatar & Video Generators": ["persona live", "ai avatar", "moomoo", "avatar", "elevenlabs"],
    "Figma & Modern UI Kits": ["figma", "goldmine for ui", "ui designers", "design upgrade", "dezards"],
    "Madurai Biryani & Non-Veg Street Eats": ["madurai", "bun parotta", "biryani", "briyani", "kari dosa"],
    "Waterfalls & Kerala Getaways": ["waterfalls", "vadattupara", "kerala", "kothamangalam", "ernakulam"],
    "SEO, AEO & Digital Search": ["seo", "aeo", "search engine", "ranking"],
    "Student & Exam Humor": ["exam", "marks", "semester", "engineering", "college meme"],
    "One-Sided Love & Breakup Quotes": ["one sided love", "breakup", "alone", "heartbreak", "kadhall"]
}


def generate_takeaway(caption: str, creator: str, category: str, subcategory: str) -> str:
    """Generates a concise 1-line takeaway summarizing the reel."""
    cleaned = re.sub(r"https?://\S+|www\.\S+|#\S+|@\S+", " ", caption or "").strip()
    lines = [line.strip() for line in cleaned.split("\n") if line.strip()]
    first_sentence = ""
    for line in lines:
        match = re.split(r"[.!?]", line)
        if match and len(match[0].strip()) > 10:
            first_sentence = match[0].strip()
            break

    if first_sentence and len(first_sentence) < 110:
        return first_sentence

    if subcategory == "AI Content Generation":
        return f"AI tools and workflows for automated content generation and multimedia creation."
    elif subcategory == "AI Coding & Agentic Workflows":
        return f"Developer workflow and coding guidance using AI models and agents."
    elif subcategory == "Video Editing & Post-Production":
        return f"Video editing workflow and visual pacing techniques for creator content."
    elif subcategory == "Figma & Design Systems":
        return f"UI/UX design principles and Figma resources for visual interface design."
    elif subcategory == "Madurai & Regional Street Eats":
        return f"Local food review highlighting popular regional street dishes and dining spots."
    elif subcategory == "Waterfalls & Scenic Nature":
        return f"Scenic destination spotlight featuring travel views and nature exploration."
    elif subcategory == "Relatable Everyday & Student Humor":
        return f"Relatable comedy sketch on daily situations, student life, and social moments."
    elif subcategory == "Cinematic Edits & BGM Status":
        return f"Cinematic video tribute set to iconic background music and dialogue."
    else:
        return f"Key insights and curated tips on {subcategory.lower()} by @{creator}."


def detect_topic_cluster(text: str) -> Optional[str]:
    """Detects if a reel belongs to a known multi-reel topic cluster."""
    text_lower = text.lower()
    for cluster_name, keywords in TOPIC_CLUSTERS.items():
        if any(kw in text_lower for kw in keywords):
            return cluster_name
    return None


def classify_reel(item: Dict[str, Any]) -> Dict[str, Any]:
    """Classifies an individual reel into category and subcategory."""
    caption = item.get("caption") or ""
    creator = (item.get("uploader") or item.get("original_creator") or "").lower()
    tags = " ".join(item.get("tags") or []).lower()
    text = f"{creator} {caption.lower()} {tags}"

    best_category = None
    best_subcategory = None
    max_cat_score = 0
    max_sub_score = 0

    for cat_name, cat_data in TAXONOMY.items():
        cat_score = 0
        # Creator match boost
        for c in cat_data.get("creators", []):
            if c in creator:
                cat_score += 6

        sub_scores = {}
        for sub_name, keywords in cat_data["subcategories"].items():
            sub_score = 0
            for kw in keywords:
                if re.search(r"\b" + re.escape(kw) + r"\b", text):
                    sub_score += 2
                    cat_score += 2
            sub_scores[sub_name] = sub_score

        if cat_score > max_cat_score:
            max_cat_score = cat_score
            best_category = cat_name
            # Pick best subcategory
            if sub_scores:
                best_sub = max(sub_scores, key=sub_scores.get)
                if sub_scores[best_sub] > 0:
                    best_subcategory = best_sub
                else:
                    best_subcategory = list(cat_data["subcategories"].keys())[0]

    # Defaults if no keywords matched
    if not best_category:
        if any(w in text for w in ["exam", "student", "college", "marks", "roast"]):
            best_category = "Comedy, Memes & Relatable Humor"
            best_subcategory = "Relatable Everyday & Student Humor"
        elif any(w in text for w in ["tamil", "video", "status", "bgm"]):
            best_category = "Cinema, Movie Edits & Cinematic BGM"
            best_subcategory = "Cinematic Edits & BGM Status"
        else:
            best_category = "Mindset, Relationships & Life Lessons"
            best_subcategory = "Motivation & Personal Growth"

    if not best_subcategory and best_category:
        best_subcategory = list(TAXONOMY[best_category]["subcategories"].keys())[0]

    takeaway = generate_takeaway(caption, creator, best_category, best_subcategory)
    cluster = detect_topic_cluster(text)

    return {
        "category": best_category,
        "subcategory": best_subcategory,
        "takeaway": takeaway,
        "topic_cluster": cluster
    }


def process_all_reels(db_path: Path) -> Dict[str, Any]:
    """Classifies all reels in database and updates metadata.json."""
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path} not found")

    db = json.loads(db_path.read_text(encoding="utf-8"))
    stats = defaultdict(lambda: defaultdict(int))
    cluster_counts = defaultdict(int)

    for url, item in db.items():
        res = classify_reel(item)
        item["category"] = res["category"]
        item["subcategory"] = res["subcategory"]
        item["takeaway"] = res["takeaway"]
        item["topic_cluster"] = res["topic_cluster"]

        stats[res["category"]][res["subcategory"]] += 1
        if res["topic_cluster"]:
            cluster_counts[res["topic_cluster"]] += 1

    # Atomic write
    tmp_path = db_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(db, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(db_path)

    return {"stats": stats, "cluster_counts": cluster_counts, "total": len(db)}


if __name__ == "__main__":
    db_file = Path("metadata.json")
    result = process_all_reels(db_file)
    print(f"Classified {result['total']} reels successfully.")
    for cat, subs in result["stats"].items():
        total_cat = sum(subs.values())
        print(f"\n{cat} ({total_cat} reels):")
        for sub, cnt in subs.items():
            print(f"  - {sub}: {cnt}")
