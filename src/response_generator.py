from typing import Dict, List, Optional
import requests


def try_ollama_refinement(prompt_context: str, user_question: str, model_name: str = "llama3.2") -> Optional[str]:
    """
    Optional local LLM integration via Ollama (100% free & offline).
    Returns None gracefully if Ollama is not installed or not running.
    """
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model_name,
                "prompt": (
                    "You are a helpful, accurate Indian Government Schemes Assistant. "
                    "Using ONLY the verified facts provided below, write a clear, warm, step-by-step "
                    "ChatGPT-style explanation answering the user's question. Do NOT invent rules, amounts, "
                    "or deadlines not present in the facts.\n\n"
                    f"User Question: {user_question}\n\n"
                    f"Verified Scheme Facts:\n{prompt_context}\n\n"
                    "Detailed Answer:"
                ),
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=4,
        )
        if response.status_code == 200:
            text = response.json().get("response", "").strip()
            if text:
                return text
    except Exception:
        return None
    return None


def _format_bullets(items: List[str]) -> str:
    return "\n".join([f"- {item}" for item in items])


def generate_detailed_response(
    user_query_en: str,
    analysis: Dict,
    all_schemes: List[Dict],
    find_group_fn,
    use_ollama: bool = False,
    ollama_model: str = "llama3.2",
) -> str:
    """
    Generates a comprehensive, ChatGPT-like conversational response tailored to the
    user's detected intent and matched government scheme.
    """
    intent: str = analysis["intent"]
    scheme: Optional[Dict] = analysis["matched_scheme"]
    used_context: bool = analysis["used_context"]

    # 1. Greeting
    if intent == "greeting" and scheme is None:
        return (
            "Hello! I am your **Multilingual Indian Government Schemes Assistant**.\n\n"
            "I can help you understand Indian government welfare schemes in detail—including **what each scheme is, "
            "who is eligible, financial benefits, required documents, step-by-step application procedures, "
            "how to check application status, and what to do if an application is rejected**.\n\n"
            "You can ask questions in **English, Hindi (हिन्दी), Telugu (తెలుగు), Tamil (தமிழ்), Gujarati (ગુજરાતી), "
            "Marathi (मराठी), Bengali (বাংলা)**, and other Indian languages—I will automatically detect your language "
            "and reply in the same language.\n\n"
            "**Try asking:**\n"
            "- *How can I apply for PM-KISAN?*\n"
            "- *What government schemes are available for students?*\n"
            "- *Explain Ayushman Bharat in detail.*"
        )

    # 2. Broad Category Discovery (e.g., "What schemes are available for students / women / farmers?")
    if intent == "category_discovery" and scheme is None:
        matching = find_group_fn(user_query_en)
        lines = [
            "Here are the major Indian government welfare schemes matching your question:\n"
        ]
        for idx, s in enumerate(matching, 1):
            lines.append(
                f"### {idx}. {s['name']}\n"
                f"- **Category:** {s['category']}\n"
                f"- **Purpose:** {s['purpose']}\n"
                f"- **Key Benefit:** {s['benefits'][0]}"
            )
        lines.append(
            "\n---\n"
            "**Next Step:** Ask me about any of these schemes (for example, *\"How can I apply for NSP Scholarship?\"* "
            "or *\"What documents are required for Sukanya Samriddhi Yojana?\"*) for a complete step-by-step guide."
        )
        return "\n\n".join(lines)

    # 3. No scheme matched and no active conversation context
    if scheme is None:
        available_names = ", ".join([f"**{s['name']}**" for s in all_schemes])
        return (
            "I want to make sure I give you accurate, verified government scheme information, so I need a bit more detail "
            "about which scheme or category you are looking for.\n\n"
            f"Currently, my verified knowledge base covers:\n{available_names}\n\n"
            "**How you can ask:**\n"
            "- Mention a scheme name directly (e.g., *\"Tell me about PM-KISAN\"* or *\"Benefits of MUDRA Yojana\"*).\n"
            "- Ask by category (e.g., *\"What schemes are available for students?\"* or *\"Schemes for women\"*).\n\n"
            "*Note: Please verify final deadlines and state-specific rules on the relevant official government portal.*"
        )

    # 4. Context acknowledgment banner for follow-up questions
    context_note = ""
    if used_context:
        context_note = f"> *Continuing from our discussion on **{scheme['name']}**:*\n\n"

    # Build intent-specific detailed sections
    if intent == "documents":
        raw_reply = (
            f"{context_note}"
            f"### Required Documents for {scheme['name']}\n\n"
            f"To apply smoothly without verification delays, keep the following documents ready before starting your application:\n\n"
            f"{_format_bullets(scheme['documents'])}\n\n"
            f"### Important Verification Tips\n"
            f"- Ensure your **name, date of birth, and Aadhaar number** match across your Aadhaar Card, bank passbook, and certificates.\n"
            f"- Your bank account should be **active and seeded with Aadhaar (DBT-enabled)** so direct benefit transfers do not fail.\n\n"
            f"*Disclaimer: Document rules may vary slightly by state; please verify current requirements on the official portal ({scheme['official_source']}).*"
        )

    elif intent == "eligibility":
        raw_reply = (
            f"{context_note}"
            f"### Eligibility Criteria for {scheme['name']}\n\n"
            f"**1. Who Is Eligible:**\n"
            f"{_format_bullets(scheme['eligibility'])}\n\n"
            f"**2. Important Exclusions (Who Cannot Apply):**\n"
            f"{_format_bullets(scheme['exclusions'])}\n\n"
            f"*Disclaimer: Please verify the latest income ceilings and category rules on the official portal ({scheme['official_source']}) before applying.*"
        )

    elif intent == "benefits":
        raw_reply = (
            f"{context_note}"
            f"### Key Benefits of {scheme['name']}\n\n"
            f"{_format_bullets(scheme['benefits'])}\n\n"
            f"**Core Objective:** {scheme['purpose']}\n\n"
            f"*Disclaimer: Benefit amounts and installment schedules are governed by central/state notifications; confirm current figures at {scheme['official_source']}.*"
        )

    elif intent == "status_and_issues":
        raw_reply = (
            f"{context_note}"
            f"### Application Status & Troubleshooting for {scheme['name']}\n\n"
            f"{_format_bullets(scheme['status_and_troubleshooting'])}\n\n"
            f"### General Checklist If Your Application Is Rejected or Delayed\n"
            f"1. **Check e-KYC & Aadhaar Seeding:** Most rejections happen due to incomplete e-KYC or unlinked bank accounts.\n"
            f"2. **Review Document Clarity:** Ensure uploaded certificates are legible, valid, and not expired.\n"
            f"3. **Contact Official Grievance Desk:** Use the official portal ({scheme['official_source']}) or designated toll-free helpline rather than third-party agents."
        )

    elif intent == "application_process":
        # Full comprehensive guide matching the exact faculty example!
        raw_reply = (
            f"{context_note}"
            f"### Complete Guide: How to Apply for {scheme['name']}\n\n"
            f"#### 1. What Is {scheme['name']}?\n"
            f"{scheme['purpose']}\n\n"
            f"#### 2. Who Is Eligible?\n"
            f"{_format_bullets(scheme['eligibility'])}\n\n"
            f"#### 3. Key Benefits\n"
            f"{_format_bullets(scheme['benefits'])}\n\n"
            f"#### 4. Required Documents\n"
            f"{_format_bullets(scheme['documents'])}\n\n"
            f"#### 5. Step-by-Step Application Procedure\n"
            f"{_format_bullets(scheme['application_procedure'])}\n\n"
            f"#### 6. How to Check Application Status & Resolve Issues\n"
            f"{_format_bullets(scheme['status_and_troubleshooting'])}\n\n"
            f"#### 7. Important Conditions & Exclusions\n"
            f"{_format_bullets(scheme['exclusions'])}\n\n"
            f"*Note: Always verify current deadlines and official instructions directly at {scheme['official_source']}.*"
        )

    else:
        # Comprehensive Overview (default when user asks "Tell me about <scheme>")
        raw_reply = (
            f"{context_note}"
            f"### {scheme['name']}\n"
            f"**Category:** {scheme['category']}\n\n"
            f"#### 1. Overview & Purpose\n"
            f"{scheme['purpose']}\n\n"
            f"#### 2. Key Benefits\n"
            f"{_format_bullets(scheme['benefits'])}\n\n"
            f"#### 3. Eligibility Criteria\n"
            f"{_format_bullets(scheme['eligibility'])}\n\n"
            f"#### 4. Important Exclusions\n"
            f"{_format_bullets(scheme['exclusions'])}\n\n"
            f"#### 5. Required Documents\n"
            f"{_format_bullets(scheme['documents'])}\n\n"
            f"#### 6. Step-by-Step Application Procedure\n"
            f"{_format_bullets(scheme['application_procedure'])}\n\n"
            f"#### 7. Application Status & Troubleshooting\n"
            f"{_format_bullets(scheme['status_and_troubleshooting'])}\n\n"
            f"**Follow-up Tip:** You can now ask follow-up questions like *\"What documents are required?\"* or *\"How do I check my status?\"* without repeating the scheme name.\n\n"
            f"*Disclaimer: Please verify current guidelines and deadlines on the official source: {scheme['official_source']}*"
        )

    # Optional Local LLM enhancement if enabled by user and Ollama is running locally
    if use_ollama:
        llm_output = try_ollama_refinement(raw_reply, user_query_en, model_name=ollama_model)
        if llm_output:
            return llm_output

    return raw_reply    