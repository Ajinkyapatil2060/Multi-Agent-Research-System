import time
import streamlit as st

from agents import (
    build_search_agent,
    build_reader_agent,
    writer_chain,
    critic_chain,
)


st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔎",
    layout="wide",
)



def to_text(content) -> str:
    """Normalise LLM output to a plain string.
    Some models (e.g. Gemini) return a list of content blocks instead of a str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "\n".join(p for p in parts if p)
    if hasattr(content, "content"):  # AIMessage etc.
        return to_text(content.content)
    return str(content)


def run_pipeline_with_ui(topic: str) -> dict:
    """Same flow as pipeline.run_research_pipeline, but reports progress to Streamlit."""
    state = {}
    progress = st.progress(0, text="Starting...")
    started = time.time()

    # Step 1 - Search
    with st.status("🔍 Step 1/4 — Search agent is working...", expanded=True) as status:
        search_agent = build_search_agent()
        result = search_agent.invoke({
            "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
        })
        state["search_results"] = to_text(result["messages"][-1].content)
        st.write("Search complete.")
        status.update(label="✅ Step 1/4 — Search complete", state="complete", expanded=False)
    progress.progress(25, text="Search done")

    # Step 2 - Reader / scraper
    with st.status("📄 Step 2/4 — Reader agent is scraping top resources...", expanded=True) as status:
        reader_agent = build_reader_agent()
        result = reader_agent.invoke({
            "messages": [("user",
                f"Based on the following search results about '{topic}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{state['search_results'][:800]}"
            )]
        })
        state["scraped_content"] = to_text(result["messages"][-1].content)
        st.write("Scraping complete.")
        status.update(label="✅ Step 2/4 — Scraping complete", state="complete", expanded=False)
    progress.progress(50, text="Scraping done")

    # Step 3 - Writer
    with st.status("✍️ Step 3/4 — Writer is drafting the report...", expanded=True) as status:
        research_combined = (
            f"SEARCH RESULTS: \n {state['search_results']} \n\n"
            f"DETAILED SCRAPED CONTENT: \n {state['scraped_content']}"
        )
        state["report"] = to_text(writer_chain.invoke({
            "topic": topic,
            "research": research_combined,
        }))
        st.write("Draft complete.")
        status.update(label="✅ Step 3/4 — Report drafted", state="complete", expanded=False)
    progress.progress(75, text="Report drafted")

    # Step 4 - Critic
    with st.status("🧐 Step 4/4 — Critic is reviewing the report...", expanded=True) as status:
        state["feedback"] = to_text(critic_chain.invoke({"report": state["report"]}))
        st.write("Review complete.")
        status.update(label="✅ Step 4/4 — Review complete", state="complete", expanded=False)

    elapsed = time.time() - started
    progress.progress(100, text=f"Done in {elapsed:.0f}s")
    state["elapsed"] = elapsed
    return state



with st.sidebar:
    st.title("🔎 Research Assistant")
    st.caption("A multi-agent pipeline")
    st.markdown(
        """
**How it works**
1. 🔍 **Search agent** finds sources
2. 📄 **Reader agent** scrapes the best one
3. ✍️ **Writer** drafts the report
4. 🧐 **Critic** reviews it
"""
    )
    st.divider()
    if st.button("🗑️ Clear results", use_container_width=True):
        st.session_state.pop("result", None)
        st.session_state.pop("topic", None)
        st.rerun()

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("Multi-Agent Research System")
st.write("Enter a topic and let the agents research, write and review a report for you.")

with st.form("research_form"):
    topic_input = st.text_input(
        "Research topic",
        placeholder="e.g. Latest advances in quantum computing",
    )
    submitted = st.form_submit_button("🚀 Run research", type="primary")

if submitted:
    if not topic_input.strip():
        st.warning("Please enter a topic first.")
    else:
        try:
            st.session_state["result"] = run_pipeline_with_ui(topic_input.strip())
            st.session_state["topic"] = topic_input.strip()
        except Exception as e:
            st.error(f"Something went wrong while running the pipeline: {e}")
            st.exception(e)

# ---------------------------------------------------------------------------
# Results (kept in session_state so they survive reruns, e.g. download clicks)
# ---------------------------------------------------------------------------
result = st.session_state.get("result")
if result:
    st.divider()
    st.subheader(f"Results: {st.session_state['topic']}")

    tab_report, tab_feedback, tab_search, tab_scraped = st.tabs(
        ["📝 Final Report", "🧐 Critic Feedback", "🔍 Search Results", "📄 Scraped Content"]
    )

    with tab_report:
        st.markdown(result["report"])
        st.download_button(
            "⬇️ Download report (.md)",
            data=result["report"],
            file_name="research_report.md",
            mime="text/markdown",
        )

    with tab_feedback:
        st.markdown(result["feedback"])

    with tab_search:
        st.markdown(result["search_results"])

    with tab_scraped:
        st.markdown(result["scraped_content"])