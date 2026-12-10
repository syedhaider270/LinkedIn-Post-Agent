import os
import streamlit as st
from groq import Groq, APIError, AuthenticationError, RateLimitError
from dotenv import load_dotenv

# Load local .env if present (ignored in production if using st.secrets)
load_dotenv()

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LinkedIn Post Agent",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants & Model Options (Current Groq Production Models)
# ---------------------------------------------------------------------------
AVAILABLE_MODELS = {
    "Llama 3.3 70B (Best for Nuanced Copywriting)": "llama-3.3-70b-versatile",
    "GPT-OSS 120B (Strong Reasoning & Strategy)": "openai/gpt-oss-120b",
    "Llama 3.1 8B Instant (Ultra-Fast Drafts)": "llama-3.1-8b-instant",
    "GPT-OSS 20B (Fast & Balanced)": "openai/gpt-oss-20b",
}

TONE_OPTIONS = [
    "Authoritative & Insightful",
    "Storytelling & Vulnerable",
    "Contrarian / Bold Take",
    "Actionable How-To / Tactical",
    "Celebratory / Milestone",
    "Casual & Conversational",
]

POST_FORMATS = [
    "Hook + Story + Takeaway + CTA",
    "Listicle / Framework Breakdown",
    "Before vs. After Transformation",
    "Short Punchy Observation (< 120 words)",
    "Problem -> Agitation -> Solution",
]


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def resolve_api_key(sidebar_key: str) -> str:
    """Resolve Groq API key priority: Sidebar > Streamlit Secrets > Environment."""
    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip()
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except FileNotFoundError:
        pass
    return os.getenv("GROQ_API_KEY", "")


def call_groq(
    client: Groq,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
) -> str:
    """Execute a chat completion call against Groq API."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=1500,
    )
    return response.choices[0].message.content.strip()


def run_post_agent(
    client: Groq,
    model: str,
    topic: str,
    audience: str,
    tone: str,
    post_format: str,
    key_points: str,
    cta_goal: str,
    include_hashtags: bool,
    emoji_level: str,
    temperature: float,
) -> dict:
    """
    Two-stage Agentic Pipeline:
    1. Strategist Agent: Extracts core angle, target pain point, and 3 scroll-stopping hooks.
    2. Copywriter Agent: Synthesizes the strategy into a high-retention LinkedIn post.
    """
    # Stage 1: Content Strategy & Hook Generation
    strategist_system = (
        "You are an elite LinkedIn Growth Strategist. Analyze the user's raw input "
        "and output a concise creative brief containing:\n"
        "1. Core Insight / Angle\n"
        "2. Target Audience Pain Point\n"
        "3. Three distinct, scroll-stopping opening hooks (under 15 words each, no clickbait)."
    )
    strategist_user = (
        f"Topic: {topic}\n"
        f"Target Audience: {audience}\n"
        f"Tone: {tone}\n"
        f"Key Points/Context: {key_points or 'None provided'}"
    )
    strategy_brief = call_groq(
        client=client,
        model=model,
        system_prompt=strategist_system,
        user_prompt=strategist_user,
        temperature=0.6,
    )

    # Stage 2: LinkedIn Copywriting Execution
    hashtag_instruction = (
        "End with 3 to 5 relevant, niche-specific hashtags."
        if include_hashtags
        else "Do NOT include any hashtags."
    )

    writer_system = (
        "You are a senior LinkedIn ghostwriter known for high-engagement, human-sounding posts.\n"
        "Follow these strict LinkedIn formatting rules:\n"
        "- Start with the strongest hook from the brief (first 2 lines must compel clicking 'See more').\n"
        "- Use generous whitespace: 1–2 sentences per paragraph max.\n"
        "- Avoid corporate buzzwords, robotic transitions ('In today's fast-paced world', 'Delve', 'Testament'), and fluff.\n"
        "- Use clean bullet points (• or ->) where helpful for readability.\n"
        f"- Emoji usage level: {emoji_level}.\n"
        f"- {hashtag_instruction}\n"
        "- Output ONLY the final LinkedIn post ready to copy-paste. Do not include preambles or explanations."
    )

    writer_user = (
        f"Write a LinkedIn post using this creative brief and constraints:\n\n"
        f"--- CREATIVE BRIEF ---\n{strategy_brief}\n\n"
        f"--- CONSTRAINTS ---\n"
        f"Structure: {post_format}\n"
        f"Tone: {tone}\n"
        f"Target Audience: {audience}\n"
        f"Key Points to Include: {key_points or 'Infer best supporting details from topic'}\n"
        f"Call-to-Action (CTA) Goal: {cta_goal or 'Encourage thoughtful comments'}"
    )

    final_post = call_groq(
        client=client,
        model=model,
        system_prompt=writer_system,
        user_prompt=writer_user,
        temperature=temperature,
    )

    return {"strategy": strategy_brief, "post": final_post}


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "generated_post" not in st.session_state:
    st.session_state.generated_post = ""
if "strategy_brief" not in st.session_state:
    st.session_state.strategy_brief = ""

# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Agent Configuration")

    sidebar_api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Optional if GROQ_API_KEY is configured in Streamlit Cloud Secrets.",
    )

    selected_model_label = st.selectbox(
        "Groq LLM Model",
        options=list(AVAILABLE_MODELS.keys()),
        index=0,
    )
    selected_model = AVAILABLE_MODELS[selected_model_label]

    temperature = st.slider(
        "Creativity (Temperature)",
        min_value=0.1,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="Lower = more focused and deterministic; Higher = more creative phrasing.",
    )

    st.divider()
    st.subheader("🎨 Formatting Rules")
    emoji_level = st.select_slider(
        "Emoji Density",
        options=["None", "Minimal (1-2)", "Moderate", "Expressive"],
        value="Minimal (1-2)",
    )
    include_hashtags = st.checkbox("Include Hashtags (3–5)", value=True)

    st.divider()
    api_key = resolve_api_key(sidebar_api_key)
    if api_key:
        st.success("Groq API Key detected", icon="✅")
    else:
        st.warning("Enter your Groq API Key above or set GROQ_API_KEY in Secrets.", icon="🔑")

# ---------------------------------------------------------------------------
# Main UI Layout
# ---------------------------------------------------------------------------
st.title("💼 LinkedIn Post Agent")
st.caption("Powered by Groq Ultra-Fast Inference • Two-Stage Strategist & Copywriter Pipeline")

col_input, col_output = st.columns([1, 1.15], gap="large")

with col_input:
    st.subheader("1. Post Brief")
    with st.form("post_generator_form"):
        topic = st.text_area(
            "Core Topic or Raw Idea *",
            placeholder="e.g., Why most junior engineers over-engineer system architecture before validating user demand...",
            height=110,
        )

        c1, c2 = st.columns(2)
        with c1:
            audience = st.text_input(
                "Target Audience",
                value="Tech Leaders, Founders & Engineers",
            )
            tone = st.selectbox("Tone of Voice", options=TONE_OPTIONS)
        with c2:
            post_format = st.selectbox("Post Structure", options=POST_FORMATS)
            cta_goal = st.text_input(
                "Call-To-Action (CTA)",
                value="Ask a specific question to spark debate in comments",
            )

        key_points = st.text_area(
            "Specific Takeaways, Metrics, or Personal Story (Optional)",
            placeholder="- Spent 3 months building microservices for 10 users\n- Switched to a monolith and shipped 4x faster\n- Lesson: Solve distribution before scale",
            height=110,
        )

        submitted = st.form_submit_button(
            "🚀 Generate LinkedIn Post",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not api_key:
            st.error("Missing Groq API Key. Please provide one in the sidebar or Streamlit Secrets.")
        elif not topic.strip():
            st.error("Please enter a Core Topic or Raw Idea.")
        else:
            try:
                client = Groq(api_key=api_key)
                with st.status("Running LinkedIn Agent...", expanded=True) as status:
                    st.write("🧠 Stage 1: Analyzing audience pain points & crafting hooks...")
                    st.write("✍️ Stage 2: Drafting high-retention LinkedIn post...")
                    result = run_post_agent(
                        client=client,
                        model=selected_model,
                        topic=topic.strip(),
                        audience=audience.strip(),
                        tone=tone,
                        post_format=post_format,
                        key_points=key_points.strip(),
                        cta_goal=cta_goal.strip(),
                        include_hashtags=include_hashtags,
                        emoji_level=emoji_level,
                        temperature=temperature,
                    )
                    st.session_state.strategy_brief = result["strategy"]
                    st.session_state.generated_post = result["post"]
                    status.update(label="Post generated!", state="complete", expanded=False)
            except AuthenticationError:
                st.error("Invalid Groq API Key. Please verify your key in the Groq Console.")
            except RateLimitError:
                st.error("Groq API rate limit reached. Wait a moment or switch to a smaller model.")
            except APIError as e:
                st.error(f"Groq API error: {e}")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

with col_output:
    st.subheader("2. Generated Output & Refinement")

    if st.session_state.generated_post:
        with st.expander("🔍 View Agent Strategy & Alternate Hooks", expanded=False):
            st.markdown(st.session_state.strategy_brief)

        # Editable preview area
        edited_post = st.text_area(
            "Final Post (Editable)",
            value=st.session_state.generated_post,
            height=340,
            key="post_editor",
        )
        st.session_state.generated_post = edited_post

        # Metrics bar
        char_count = len(edited_post)
        word_count = len(edited_post.split())
        m1, m2, m3 = st.columns(3)
        m1.metric("Characters", f"{char_count} / 3,000")
        m2.metric("Words", word_count)
        m3.metric("Read Time", f"~{max(1, round(word_count / 200 * 60))} sec")

        # One-click copy box
        st.caption("Quick Copy (click the copy icon in the top-right corner of the box):")
        st.code(edited_post, language=None)

        # Iterative Agent Refinement
        st.divider()
        refine_col1, refine_col2 = st.columns([3, 1])
        with refine_col1:
            refinement_instruction = st.text_input(
                "Refine this draft",
                placeholder="e.g., Make the hook punchier, shorten by 30%, or make it sound less formal...",
                label_visibility="collapsed",
            )
        with refine_col2:
            refine_clicked = st.button("✨ Refine", use_container_width=True)

        if refine_clicked and refinement_instruction.strip():
            if not api_key:
                st.error("Missing Groq API Key.")
            else:
                try:
                    client = Groq(api_key=api_key)
                    with st.spinner("Refining post..."):
                        refined = call_groq(
                            client=client,
                            model=selected_model,
                            system_prompt=(
                                "You are an expert LinkedIn editor. Revise the provided LinkedIn post "
                                "strictly according to the user's feedback while preserving high-readability "
                                "LinkedIn formatting. Output ONLY the revised post."
                            ),
                            user_prompt=(
                                f"Original Post:\n{st.session_state.generated_post}\n\n"
                                f"Requested Revision:\n{refinement_instruction.strip()}"
                            ),
                            temperature=temperature,
                        )
                        st.session_state.generated_post = refined
                        st.rerun()
                except Exception as e:
                    st.error(f"Refinement failed: {e}")
    else:
        st.info("Fill out the Post Brief on the left and click **Generate LinkedIn Post** to start.")
