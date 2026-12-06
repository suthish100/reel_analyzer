"""
video_analyzer.py - Full-Video Multimodal AI Analysis & Structured Output Parser

Builds the complete video analysis prompt and parses the 7-section structured
JSON output (A. Video Overview through G. Classification) while distinguishing
directly observed facts from inferred recommendations.
"""

import json
import logging
import re
from typing import Any, Dict, List

from ai_providers import BaseVideoAIProvider
from classifier import TAXONOMY

logger = logging.getLogger("reelvault.analyzer")


def build_full_video_prompt(reel_record: Dict[str, Any]) -> str:
    """
    Constructs the multimodal prompt for full-video analysis.
    Uses the uploaded video as primary input; caption/creator are supplemental context only.
    """
    categories_list = "\n".join(
        f"- {cat}: {', '.join(cdata['subcategories'].keys())}"
        for cat, cdata in TAXONOMY.items()
    )

    caption = (reel_record.get("caption") or "").strip()
    creator = reel_record.get("uploader") or reel_record.get("original_creator") or "unknown"

    return f"""You are an expert multimodal video analyst. Analyze the COMPLETE uploaded Instagram Reel video (every visual frame, screen recording, UI, text/code overlay, and all spoken audio/speech).

Supplemental metadata (DO NOT substitute this for watching the video; use the actual video content as your primary source of truth):
- Creator handle: @{creator}
- Caption (may be sparse, clickbait, or unrelated): {caption[:500] if caption else "(none)"}

Available Categories & Subcategories (choose the closest fit, or propose a clear one if needed):
{categories_list}

CRITICAL RULES:
1. Analyze the actual video visuals and audio from start to finish.
2. Distinguish what you DIRECTLY OBSERVED in the video from what you INFERRED or recommended.
3. Do NOT hallucinate tools, code, or steps that do not appear in the video or audio. If something is unclear or cut off, state that explicitly.
4. Support English, Tamil, and Tanglish (Tamil + English) speech if spoken in the audio.
5. Return ONLY a valid JSON object matching this exact structure:

{{
  "video_overview": {{
    "main_subject": "string",
    "creator_objective": "string",
    "core_concept": "string",
    "detailed_summary": "string (3-5 sentences covering the full video arc)"
  }},
  "visual_analysis": {{
    "scenes_and_timestamps": [
      {{"timestamp": "00:00-00:05", "description": "string"}}
    ],
    "screen_demonstrations": ["string"],
    "applications_and_interfaces": ["string"],
    "on_screen_text_and_code": ["string"],
    "important_visual_actions": ["string"]
  }},
  "audio_analysis": {{
    "spoken_explanations": "string (summary of what is spoken in the video)",
    "important_terminology": ["string"],
    "technical_explanations": ["string"],
    "detected_languages": ["string (e.g. English, Tamil, Tanglish, Music-only)"]
  }},
  "tools_and_technologies": {{
    "tool_names": ["string"],
    "frameworks": ["string"],
    "platforms": ["string"],
    "programming_languages": ["string"],
    "services_and_dependencies": ["string"]
  }},
  "practical_knowledge": {{
    "key_takeaways": ["string"],
    "problem_being_solved": "string",
    "practical_applications": ["string"],
    "implementation_possibilities": ["string"]
  }},
  "implementation_guide": {{
    "step_by_step_workflow": ["string"],
    "code_examples": ["string (only if relevant or shown/implied)"],
    "prerequisites": ["string"],
    "limitations": ["string"],
    "production_considerations": ["string"]
  }},
  "classification": {{
    "main_category": "string",
    "subcategory": "string",
    "keywords": ["string"],
    "related_topics": ["string"],
    "difficulty_level": "Beginner | Intermediate | Advanced | N/A"
  }},
  "observed_vs_inferred": {{
    "directly_observed_in_video": ["string"],
    "inferred_or_recommended": ["string"]
  }}
}}"""


def parse_and_normalize_analysis(raw_text: str) -> Dict[str, Any]:
    """Parses raw JSON text from the AI provider and ensures all 7 required sections exist."""
    cleaned = raw_text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("AI analysis response is not a JSON object")

    def _ensure_dict(key: str, default: Dict[str, Any]) -> Dict[str, Any]:
        val = parsed.get(key)
        if not isinstance(val, dict):
            return default
        merged = dict(default)
        for sub_k, sub_v in val.items():
            if sub_v is not None:
                merged[sub_k] = sub_v
        return merged

    normalized = {
        "video_overview": _ensure_dict("video_overview", {
            "main_subject": "",
            "creator_objective": "",
            "core_concept": "",
            "detailed_summary": "",
        }),
        "visual_analysis": _ensure_dict("visual_analysis", {
            "scenes_and_timestamps": [],
            "screen_demonstrations": [],
            "applications_and_interfaces": [],
            "on_screen_text_and_code": [],
            "important_visual_actions": [],
        }),
        "audio_analysis": _ensure_dict("audio_analysis", {
            "spoken_explanations": "",
            "important_terminology": [],
            "technical_explanations": [],
            "detected_languages": [],
        }),
        "tools_and_technologies": _ensure_dict("tools_and_technologies", {
            "tool_names": [],
            "frameworks": [],
            "platforms": [],
            "programming_languages": [],
            "services_and_dependencies": [],
        }),
        "practical_knowledge": _ensure_dict("practical_knowledge", {
            "key_takeaways": [],
            "problem_being_solved": "",
            "practical_applications": [],
            "implementation_possibilities": [],
        }),
        "implementation_guide": _ensure_dict("implementation_guide", {
            "step_by_step_workflow": [],
            "code_examples": [],
            "prerequisites": [],
            "limitations": [],
            "production_considerations": [],
        }),
        "classification": _ensure_dict("classification", {
            "main_category": "",
            "subcategory": "",
            "keywords": [],
            "related_topics": [],
            "difficulty_level": "N/A",
        }),
        "observed_vs_inferred": _ensure_dict("observed_vs_inferred", {
            "directly_observed_in_video": [],
            "inferred_or_recommended": [],
        }),
    }
    return normalized


def analyze_video_with_provider(
    video_stream: Any,
    reel_record: Dict[str, Any],
    provider: BaseVideoAIProvider,
) -> Dict[str, Any]:
    """Runs full-video multimodal analysis through the given provider and normalizes output."""
    prompt = build_full_video_prompt(reel_record)
    raw_response = provider.analyze_video(video_stream, prompt)
    return parse_and_normalize_analysis(raw_response)
