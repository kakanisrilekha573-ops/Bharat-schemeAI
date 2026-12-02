import streamlit as st
from src.multilingual import (
    SUPPORTED_LANGUAGES,
    detect_language,
    get_language_name,
    translate_from_english,
    translate_to_english,
)
from src.nlp_engine import GovtSchemeNLPEngine
from src.response_generator import generate_detailed_response

# -----------------------------------------------------------------------------
# Page Configuration & Custom ChatGPT-Style Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="JanSahayak AI – Multilingual Govt Schemes Chatbot",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .meta-badge {
        display: inline-block;
        padding: 3px 10px;
        margin-right: 6px;
        margin-bottom: 6px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 500;
        background-color: rgba(49, 51, 63, 0.08);
        border: 1px solid rgba(49, 51, 63, 0.15);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Cached NLP Engine Initialization
# -----------------------------------------------------------------------------
@st.cache_resource
def load_nlp_engine() -> GovtSchemeNLPEngine:
    return GovtSchemeNLPEngine("data/schemes_dataset.json")


nlp_engine = load_nlp_engine()


# -----------------------------------------------------------------------------
# Session State Management (Chat History & Conversational Context)
# -----------------------------------------------------------------------------
def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "### Namaste! Welcome to **Bharat Scheme AI** 🇮🇳\n"
                   
                ),
                "meta": None,
            }
        ]
    if "active_scheme_id" not in st.session_state:
        st.session_state.active_scheme_id = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


init_session_state()


# -----------------------------------------------------------------------------
# Sidebar: Project Overview, Context Tracker, Topics & Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("Bharat Scheme AI")
    st.caption("NLP Mini Project – Multilingual Government Schemes Assistant")

    if st.button("🗑️ Clear Chat & Reset Context", use_container_width=True):
        st.session_state.messages = []
        st.session_state.active_scheme_id = None
        init_session_state()
        st.rerun()

    st.divider()

    # Active Conversation Context Display
    st.subheader("🧠 Active Context")
    if st.session_state.active_scheme_id:
        active_name = nlp_engine.scheme_by_id[st.session_state.active_scheme_id]["name"]
        st.success(f"**Topic:** {active_name}")
        st.caption("Follow-up questions (e.g., *'What documents are required?'*) will automatically use this scheme.")
    else:
        st.info("No scheme locked yet. Ask about any scheme to start context tracking.")

    st.divider()

    # Covered Government Schemes
    st.subheader("📚 Covered Schemes")
    for s in nlp_engine.schemes:
        st.markdown(f"- **{s['name']}** *({s['category']})*")

    st.divider()

    # Multilingual & NLP Diagnostics Toggle
    st.subheader("⚙️ NLP & Model Settings")
    show_nlp_debug = st.checkbox("Show NLP Pipeline Analysis Badges", value=True)
    use_ollama = st.checkbox("Enable Local Ollama LLM (Optional)", value=False)
    ollama_model = "llama3.2"
    if use_ollama:
        ollama_model = st.text_input("Ollama Model Name", value="llama3.2")
        st.caption("Requires Ollama running locally on port 11434. Automatically falls back if unavailable.")

    with st.expander("🌐 Supported Indian Languages"):
        for code, label in SUPPORTED_LANGUAGES.items():
            st.write(f"• `{code}` — {label}")


# -----------------------------------------------------------------------------
# Main Chat Header & Suggested Prompts
# -----------------------------------------------------------------------------
st.title("🏛️ Government Schemes Chatbot")
st.caption("Powered by NLP Preprocessing, TF-IDF + Logistic Regression Intent Classification, Semantic Retrieval & Multilingual Translation")

st.markdown("**💡 Quick Demo Questions (Click to Ask):**")
col1, col2, col3, col4 = st.columns(4)

sample_queries = [
    ("🌾 How to apply for PM-KISAN?", "How can I apply for PM Kisan?"),
    ("🎓 Schemes for students", "What government schemes are available for students?"),
    ("🏥 Explain Ayushman Bharat", "Explain Ayushman Bharat."),
    ("🇮🇳 हिन्दी में पूछें", "पीएम किसान योजना के लिए कौन से दस्तावेज आवश्यक हैं?"),
]

for col, (btn_label, query_text) in zip([col1, col2, col3, col4], sample_queries):
    if col.button(btn_label, use_container_width=True):
        st.session_state.pending_prompt = query_text

st.divider()

# -----------------------------------------------------------------------------
# Display Chat History
# -----------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta") and show_nlp_debug:
            m = msg["meta"]
            st.markdown(
                f"<span class='meta-badge'>🌐 Language: {m['language']}</span>"
                f"<span class='meta-badge'>🎯 Intent: {m['intent']} ({m['intent_conf']:.0%})</span>"
                f"<span class='meta-badge'>📑 Scheme: {m['scheme_name']}</span>"
                f"<span class='meta-badge'>🔗 Context Used: {'Yes' if m['used_context'] else 'No'}</span>",
                unsafe_allow_html=True,
            )


# -----------------------------------------------------------------------------
# Handle User Input (From Chat Input Box or Suggested Buttons)
# -----------------------------------------------------------------------------
def process_user_message(user_text: str):
    # Append user bubble
    st.session_state.messages.append({"role": "user", "content": user_text, "meta": None})
    with st.chat_message("user"):
        st.markdown(user_text)

    # Generate assistant response with loading spinner
    with st.chat_message("assistant"):
        with st.spinner("Detecting language, analyzing intent, and retrieving verified scheme details..."):
            # Step 1: Detect user language
            detected_lang = detect_language(user_text)
            lang_label = get_language_name(detected_lang)

            # Step 2: Translate query to English for NLP processing
            query_en = translate_to_english(user_text, detected_lang)

            # Step 3: Run NLP Intent Classification + Semantic Scheme Matching + Context Check
            analysis = nlp_engine.analyze_query(
                query_en=query_en,
                active_scheme_id=st.session_state.active_scheme_id,
            )

            # Step 4: Update active scheme context if a scheme was identified
            matched_scheme = analysis["matched_scheme"]
            if matched_scheme is not None:
                st.session_state.active_scheme_id = matched_scheme["id"]

            # Step 5: Generate detailed ChatGPT-like structured response in English
            response_en = generate_detailed_response(
                user_query_en=query_en,
                analysis=analysis,
                all_schemes=nlp_engine.schemes,
                find_group_fn=nlp_engine.find_schemes_by_group,
                use_ollama=use_ollama,
                ollama_model=ollama_model,
            )

            # Step 6: Translate response back to user's original language
            final_response = translate_from_english(response_en, detected_lang)

            meta_info = {
                "language": lang_label,
                "intent": analysis["intent"],
                "intent_conf": analysis["intent_confidence"],
                "scheme_name": matched_scheme["name"] if matched_scheme else "General / Multiple",
                "used_context": analysis["used_context"],
            }

            st.markdown(final_response)
            if show_nlp_debug:
                st.markdown(
                    f"<span class='meta-badge'>🌐 Language: {meta_info['language']}</span>"
                    f"<span class='meta-badge'>🎯 Intent: {meta_info['intent']} ({meta_info['intent_conf']:.0%})</span>"
                    f"<span class='meta-badge'>📑 Scheme: {meta_info['scheme_name']}</span>"
                    f"<span class='meta-badge'>🔗 Context Used: {'Yes' if meta_info['used_context'] else 'No'}</span>",
                    unsafe_allow_html=True,
                )

    st.session_state.messages.append(
        {"role": "assistant", "content": final_response, "meta": meta_info}
    )


user_input = st.chat_input("Ask any question about Indian government schemes in English, Hindi, Telugu, Tamil...")

if st.session_state.pending_prompt:
    prompt_to_run = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    process_user_message(prompt_to_run)
    st.rerun()
elif user_input:
    process_user_message(user_input)