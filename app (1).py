import secrets
from urllib.parse import urlencode

import requests
import streamlit as st
from groq import Groq


# -------------------------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------------------------
st.set_page_config(
    page_title="LinkedIn AI Post Studio",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------------------------------------------
# CONFIGURATION HELPERS
# -------------------------------------------------------------------
def get_setting(name: str, default: str = "") -> str:
    """Read a value from Streamlit secrets, falling back to environment variables."""
    try:
        value = st.secrets.get(name, default)
        if value:
            return str(value)
    except Exception:
        pass

    import os
    return os.getenv(name, default)


GROQ_API_KEY = get_setting("GROQ_API_KEY")
GROQ_MODEL = get_setting("GROQ_MODEL", "llama-3.3-70b-versatile")

LINKEDIN_CLIENT_ID = get_setting("LINKEDIN_CLIENT_ID")
LINKEDIN_CLIENT_SECRET = get_setting("LINKEDIN_CLIENT_SECRET")
LINKEDIN_REDIRECT_URI = get_setting("LINKEDIN_REDIRECT_URI")
LINKEDIN_VERSION = get_setting("LINKEDIN_VERSION")

AUTHORIZE_URL = "https://www.linkedin.com/oauth/v2/authorization"
TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
POSTS_URL = "https://api.linkedin.com/rest/posts"

# The scopes below require the corresponding LinkedIn products/permissions
# to be enabled for your LinkedIn Developer application.
LINKEDIN_SCOPES = "openid profile w_member_social"


# -------------------------------------------------------------------
# SESSION STATE
# -------------------------------------------------------------------
defaults = {
    "generated_post": "",
    "linkedin_access_token": "",
    "linkedin_profile": {},
    "oauth_state": "",
    "last_published_post_id": "",
    "last_published_content": "",
    "publish_confirmed": False,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# -------------------------------------------------------------------
# STYLING
# -------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {max-width: 1100px; padding-top: 2rem; padding-bottom: 3rem;}
    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 18px;
        background: linear-gradient(115deg, #0A66C2 0%, #174B83 55%, #102A43 100%);
        color: white;
        margin-bottom: 1.4rem;
    }
    .hero h1 {color: white; margin-bottom: .25rem;}
    .hero p {color: #e8f2fc; margin-bottom: 0;}
    .small-muted {color: #7b8490; font-size: .9rem;}
    div.stButton > button {border-radius: 9px; min-height: 2.7rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# LINKEDIN OAUTH CALLBACK
# -------------------------------------------------------------------
def handle_linkedin_callback():
    """Process LinkedIn's redirect back to this Streamlit app."""
    params = st.query_params
    code = params.get("code")
    returned_state = params.get("state")
    oauth_error = params.get("error")
    oauth_error_description = params.get("error_description")

    if oauth_error:
        st.error(
            "LinkedIn authorization was not completed. "
            f"{oauth_error_description or oauth_error}"
        )
        st.query_params.clear()
        return

    if not code:
        return

    expected_state = st.session_state.get("oauth_state", "")
    if not expected_state or not returned_state or not secrets.compare_digest(
        str(expected_state), str(returned_state)
    ):
        st.error("OAuth state validation failed. Please connect LinkedIn again.")
        st.query_params.clear()
        st.session_state.oauth_state = ""
        return

    if not all(
        [LINKEDIN_CLIENT_ID, LINKEDIN_CLIENT_SECRET, LINKEDIN_REDIRECT_URI]
    ):
        st.error("LinkedIn credentials or redirect URL are missing in app secrets.")
        st.query_params.clear()
        return

    try:
        token_response = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": LINKEDIN_REDIRECT_URI,
                "client_id": LINKEDIN_CLIENT_ID,
                "client_secret": LINKEDIN_CLIENT_SECRET,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30,
        )
        token_response.raise_for_status()
        token_data = token_response.json()
        access_token = token_data.get("access_token")

        if not access_token:
            raise ValueError("LinkedIn did not return an access token.")

        profile_response = requests.get(
            USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=30,
        )
        profile_response.raise_for_status()
        profile_data = profile_response.json()

        member_id = profile_data.get("sub")
        if not member_id:
            raise ValueError(
                "LinkedIn did not return a member identifier in its user profile."
            )

        st.session_state.linkedin_access_token = access_token
        st.session_state.linkedin_profile = {
            "id": member_id,
            "name": profile_data.get("name", "LinkedIn member"),
            "picture": profile_data.get("picture", ""),
        }
        st.session_state.oauth_state = ""
        st.query_params.clear()
        st.success("Your LinkedIn account is connected.")
        st.rerun()

    except requests.HTTPError as exc:
        detail = ""
        if exc.response is not None:
            detail = exc.response.text[:1000]
        st.error(
            "LinkedIn authentication failed. Check your OAuth settings, redirect "
            f"URL, products and scopes. Details: {detail or str(exc)}"
        )
        st.query_params.clear()
    except (requests.RequestException, ValueError) as exc:
        st.error(f"Could not complete LinkedIn sign-in: {exc}")
        st.query_params.clear()


# -------------------------------------------------------------------
# GROQ POST GENERATION
# -------------------------------------------------------------------
def generate_linkedin_post(
    topic: str,
    objective: str,
    audience: str,
    tone: str,
    length: str,
    instructions: str,
) -> str:
    """Generate a LinkedIn post using Groq chat completions."""
    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to .streamlit/secrets.toml "
            "or Streamlit Community Cloud secrets."
        )

    word_targets = {
        "Short (100–150 words)": "100–150 words",
        "Medium (150–250 words)": "150–250 words",
        "Long (250–350 words)": "250–350 words",
    }

    system_prompt = """
You are an expert LinkedIn content strategist and professional copywriter.
Write original, credible, engaging LinkedIn posts.
Use a strong opening hook, short readable paragraphs, useful insights,
and a natural closing question or call to action where appropriate.
Use emojis sparingly and add 3–5 relevant hashtags at the end.
Never invent the user's personal achievements, experiences, credentials,
statistics, quotes, or factual claims. If personal details are not supplied,
write generally rather than pretending the user experienced them.
Return only the post text, without an introduction or explanation.
"""

    user_prompt = f"""
Create one LinkedIn post using these preferences:

Topic: {topic}
Objective: {objective}
Target audience: {audience}
Writing tone: {tone}
Target length: {word_targets[length]}
Additional instructions / facts supplied by the user:
{instructions if instructions.strip() else "No additional instructions."}

Important:
- Keep the post relevant to the topic and target audience.
- Do not fabricate personal stories, results, data, or accomplishments.
- Make the post easy to read on LinkedIn.
- Include 3–5 relevant hashtags at the end.
- Return only the final post.
"""

    client = Groq(api_key=GROQ_API_KEY)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.7,
        max_tokens=1200,
    )

    result = completion.choices[0].message.content
    if not result or not result.strip():
        raise ValueError("Groq returned an empty response. Please try again.")
    return result.strip()


# -------------------------------------------------------------------
# LINKEDIN AUTHORIZATION AND PUBLISHING
# -------------------------------------------------------------------
def build_linkedin_authorization_url() -> str:
    """Create the LinkedIn OAuth authorization URL."""
    if not all(
        [LINKEDIN_CLIENT_ID, LINKEDIN_CLIENT_SECRET, LINKEDIN_REDIRECT_URI]
    ):
        raise ValueError("LinkedIn OAuth credentials are not configured.")

    state = secrets.token_urlsafe(24)
    st.session_state.oauth_state = state

    query = urlencode(
        {
            "response_type": "code",
            "client_id": LINKEDIN_CLIENT_ID,
            "redirect_uri": LINKEDIN_REDIRECT_URI,
            "state": state,
            "scope": LINKEDIN_SCOPES,
        }
    )
    return f"{AUTHORIZE_URL}?{query}"


def publish_linkedin_post(post_text: str) -> tuple[bool, str]:
    """Publish a text-only post to the authenticated member's LinkedIn profile."""
    token = st.session_state.get("linkedin_access_token")
    profile = st.session_state.get("linkedin_profile", {})
    member_id = profile.get("id")

    if not token or not member_id:
        return False, "Connect your LinkedIn account before publishing."

    if not LINKEDIN_VERSION:
        return (
            False,
            "LINKEDIN_VERSION is missing. Add a currently supported YYYYMM "
            "version from LinkedIn's Posts API documentation to app secrets.",
        )

    if not post_text.strip():
        return False, "Your post is empty."

    payload = {
        "author": f"urn:li:person:{member_id}",
        "commentary": post_text.strip(),
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "LinkedIn-Version": LINKEDIN_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            POSTS_URL, json=payload, headers=headers, timeout=30
        )
        if response.status_code == 201:
            post_id = response.headers.get("x-restli-id", "Created")
            return True, post_id

        if response.status_code == 401:
            return False, "LinkedIn rejected the access token. Reconnect your account."

        if response.status_code == 403:
            return (
                False,
                "LinkedIn denied publishing. Confirm that your app has the "
                "Share on LinkedIn product and w_member_social permission.",
            )

        return (
            False,
            f"LinkedIn returned HTTP {response.status_code}: {response.text[:1200]}",
        )

    except requests.RequestException as exc:
        return False, f"Network error while contacting LinkedIn: {exc}"


# -------------------------------------------------------------------
# HANDLE OAUTH REDIRECT BEFORE SHOWING THE MAIN UI
# -------------------------------------------------------------------
handle_linkedin_callback()


# -------------------------------------------------------------------
# SIDEBAR NAVIGATION
# -------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 💼 LinkedIn AI Studio")
    st.caption("Generate • Refine • Publish")
    page = st.radio(
        "Navigation",
        ["Generate Post", "Publish Post", "About"],
        label_visibility="collapsed",
    )

    st.divider()
    if st.session_state.linkedin_access_token:
        st.success("LinkedIn connected")
        st.write(st.session_state.linkedin_profile.get("name", "LinkedIn member"))
        if st.button("Disconnect LinkedIn", use_container_width=True):
            st.session_state.linkedin_access_token = ""
            st.session_state.linkedin_profile = {}
            st.session_state.oauth_state = ""
            st.success("Disconnected from LinkedIn.")
            st.rerun()
    else:
        st.warning("LinkedIn not connected")


# -------------------------------------------------------------------
# PAGE HEADER
# -------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>LinkedIn AI Post Studio</h1>
      <p>Turn your ideas into professional LinkedIn posts. Generate, refine and publish.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# GENERATE POST PAGE
# -------------------------------------------------------------------
if page == "Generate Post":
    st.subheader("✍️ Create your LinkedIn post")
    st.write("Tell the AI what you want to communicate. You can edit the result.")

    with st.form("post_generator_form"):
        topic = st.text_input(
            "Post topic *",
            placeholder="e.g. Artificial Intelligence in Manufacturing",
        )

        col1, col2 = st.columns(2)
        with col1:
            objective = st.selectbox(
                "Post objective",
                [
                    "Educational / Informative",
                    "Professional Achievement",
                    "Personal Experience / Storytelling",
                    "Thought Leadership",
                    "Industry Insights",
                    "Motivational",
                    "Project Updates",
                    "Career Development",
                    "Promotional / Business Awareness",
                ],
            )
            audience = st.selectbox(
                "Target audience",
                [
                    "Engineers",
                    "Engineering Managers",
                    "Business Professionals",
                    "Entrepreneurs",
                    "Recruiters / HR Professionals",
                    "Students / Fresh Graduates",
                    "General LinkedIn Audience",
                ],
            )
        with col2:
            tone = st.selectbox(
                "Writing tone",
                [
                    "Professional",
                    "Conversational",
                    "Inspirational",
                    "Informative",
                    "Storytelling",
                    "Thought-provoking",
                    "Friendly and Engaging",
                ],
            )
            length = st.selectbox(
                "Post length",
                [
                    "Short (100–150 words)",
                    "Medium (150–250 words)",
                    "Long (250–350 words)",
                ],
                index=1,
            )

        instructions = st.text_area(
            "Additional instructions (optional)",
            placeholder=(
                "Add personal experience, key points, keywords, facts, "
                "or a message you want included..."
            ),
            height=110,
        )

        submitted = st.form_submit_button(
            "✨ Generate LinkedIn Post", type="primary", use_container_width=True
        )

    if submitted:
        if not topic.strip():
            st.warning("Please enter a topic first.")
        else:
            try:
                with st.spinner("Generating your LinkedIn post with Groq AI..."):
                    st.session_state.generated_post = generate_linkedin_post(
                        topic, objective, audience, tone, length, instructions
                    )
                    st.session_state.publish_confirmed = False
                st.success("Your LinkedIn post has been generated.")
            except Exception as exc:
                st.error(f"Post generation failed: {exc}")

    if st.session_state.generated_post:
        st.divider()
        st.subheader("📝 Review and edit your post")
        edited_post = st.text_area(
            "Your post (editable)",
            key="generated_post",
            height=330,
        )
        word_count = len(edited_post.split())
        character_count = len(edited_post)

        metric1, metric2 = st.columns(2)
        metric1.metric("Words", word_count)
        metric2.metric("Characters", character_count)

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Clear post", use_container_width=True):
                st.session_state.generated_post = ""
                st.session_state.publish_confirmed = False
                st.rerun()
        with col_b:
            if st.button("Go to publishing →", type="primary", use_container_width=True):
                st.session_state.selected_publish_post = edited_post
                st.info("Open Publish Post from the sidebar to review and publish.")


# -------------------------------------------------------------------
# PUBLISH POST PAGE
# -------------------------------------------------------------------
elif page == "Publish Post":
    st.subheader("🚀 Publish to LinkedIn")

    if st.session_state.linkedin_access_token:
        profile = st.session_state.linkedin_profile
        st.success(f"Connected as {profile.get('name', 'LinkedIn member')}")
        if profile.get("picture"):
            st.image(profile["picture"], width=65)
    else:
        st.info("Connect your LinkedIn account to enable direct publishing.")

        missing = [
            name
            for name, value in [
                ("LINKEDIN_CLIENT_ID", LINKEDIN_CLIENT_ID),
                ("LINKEDIN_CLIENT_SECRET", LINKEDIN_CLIENT_SECRET),
                ("LINKEDIN_REDIRECT_URI", LINKEDIN_REDIRECT_URI),
            ]
            if not value
        ]
        if missing:
            st.warning("Configure these secrets first: " + ", ".join(missing))
        else:
            try:
                authorization_url = build_linkedin_authorization_url()
                st.link_button(
                    "Connect LinkedIn Account",
                    authorization_url,
                    type="primary",
                    use_container_width=True,
                )
                st.caption(
                    "You will be redirected to LinkedIn to review and approve "
                    "the requested permissions."
                )
            except ValueError as exc:
                st.error(str(exc))

    default_post = st.session_state.get(
        "selected_publish_post", st.session_state.generated_post
    )
    if default_post:
        st.divider()
        st.write("Review your content before publishing.")
        publish_text = st.text_area(
            "LinkedIn post content",
            value=default_post,
            height=330,
            key="publish_editor",
        )
        c1, c2 = st.columns(2)
        c1.metric("Words", len(publish_text.split()))
        c2.metric("Characters", len(publish_text))

        st.warning(
            "Publishing sends this text to your LinkedIn profile. "
            "Review it carefully before continuing."
        )

        confirm = st.checkbox("I have reviewed this post and want to publish it.")
        if st.button(
            "Publish on LinkedIn",
            type="primary",
            use_container_width=True,
            disabled=(
                not st.session_state.linkedin_access_token
                or not publish_text.strip()
                or not confirm
            ),
        ):
            # Basic duplicate-click guard for this browser session.
            if (
                st.session_state.last_published_content == publish_text.strip()
                and st.session_state.last_published_post_id
            ):
                st.warning(
                    "This exact text was already submitted in this session. "
                    "Change the content if you intend to publish another post."
                )
            else:
                with st.spinner("Sending your post to LinkedIn..."):
                    success, result = publish_linkedin_post(publish_text)

                if success:
                    st.session_state.last_published_content = publish_text.strip()
                    st.session_state.last_published_post_id = result
                    st.success("LinkedIn confirmed that your post was created.")
                    st.code(f"LinkedIn post ID: {result}")
                    st.link_button(
                        "Open LinkedIn",
                        "https://www.linkedin.com/feed/",
                    )
                else:
                    st.error(result)
    else:
        st.info("Generate a post first, or enter your content after generating one.")


# -------------------------------------------------------------------
# ABOUT PAGE
# -------------------------------------------------------------------
elif page == "About":
    st.subheader("About this application")
    st.write(
        "LinkedIn AI Post Studio is a simple MVP that helps you create "
        "professional LinkedIn content with Groq and publish text posts "
        "through LinkedIn's official API."
    )
    st.markdown(
        """
        **Technology stack**
        - Streamlit — web interface
        - Groq — AI text generation
        - LinkedIn OAuth 2.0 — account authorization
        - LinkedIn Posts API — publishing
        - GitHub — source code and version control

        **How to use**
        1. Generate a post on the Generate Post page.
        2. Review and edit the generated text.
        3. Connect LinkedIn on the Publish Post page.
        4. Confirm the text and publish.

        **MVP limitations**
        - Text-only posts; no images, videos or scheduling.
        - OAuth access tokens are held in the current Streamlit session.
        - Reconnecting may be necessary after a session reset or token expiry.
        - LinkedIn must grant your developer application the required API access.
        """
    )

st.divider()
st.caption("Built with Streamlit + Groq + LinkedIn API")
