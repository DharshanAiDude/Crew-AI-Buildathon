import os
import time
import streamlit as st
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileWriterTool

# Load environment variables from .env file
load_dotenv(override=True)

# -------------------------------------------------------------
# 1. Page Configuration
# -------------------------------------------------------------
st.set_page_config(
    page_title="Customer Support Assistant - Enterprise Edition",
    page_icon="🤖",
    layout="wide"
)

# Fetch API Keys from environment
openai_key = os.getenv("OPENAI_API_KEY")
serper_key = os.getenv("SERPER_API_KEY")

# -------------------------------------------------------------
# 2. Sidebar Panel: System Details, API Status & Settings
# -------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Control Panel & Details")
    st.divider()

    # --- API Status Details ---
    st.subheader("🔑 API Diagnostics")

    if openai_key:
        st.success("✅ **OpenAI API Key Found**")
    else:
        st.error("❌ **OpenAI API Key Missing** (`OPENAI_API_KEY`)")

    if serper_key:
        st.success("✅ **Serper API Key Found**")
    else:
        st.warning("⚠️ **Serper API Key Missing** (`SERPER_API_KEY`)")

    if openai_key:
        st.info("⚡ **System Status:** Ready for execution")
    else:
        st.error("🛑 **System Status:** Blocked (Missing OpenAI Key)")

    st.divider()

    # --- Workflow Configuration Details ---
    st.subheader("🛠️ Engine Settings")

    selected_model = st.selectbox(
        "LLM Engine",
        options=["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        index=0,
        help="Select OpenAI model engine for agent reasoning."
    )

    execution_process = st.radio(
        "Execution Strategy",
        options=["Sequential Execution", "Parallel Execution (Fast)"],
        index=0,
        help="Sequential runs agents step-by-step; Parallel runs Knowledge and Research tasks simultaneously."
    )

    max_iter_count = st.slider("Max Agent Iteration Limit", min_value=1, max_value=5, value=3)

    st.divider()

    # --- File Manager & Metrics Details ---
    st.subheader("📁 Output File Details")
    log_filename = st.text_input("Log Output File", value="support_log.txt")

    if os.path.exists(log_filename):
        file_size_bytes = os.path.getsize(log_filename)
        st.caption(f"File status: `{log_filename}` exists ({file_size_bytes} bytes)")
        if st.button("🗑️ Clear Existing Log"):
            os.remove(log_filename)
            st.rerun()
    else:
        st.caption("File status: No active log file on disk.")

# -------------------------------------------------------------
# 3. Main Header & Input Query Form
# -------------------------------------------------------------
st.title("🤖 Customer Support Multi-Agent Assistant")
st.markdown("An enterprise-grade multi-agent support orchestrator powered by CrewAI.")
st.divider()

st.subheader("💬 Enter Support Request")
user_query = st.text_area(
    "Customer Query / Support Ticket Description:",
    placeholder="e.g., What are the best practices for post-quantum cryptography migration strategies in enterprise systems?",
    height=120
)

# Submit button control
is_run_disabled = not bool(openai_key)
run_button = st.button("🚀 Process Support Request", type="primary", disabled=is_run_disabled)

# -------------------------------------------------------------
# 4. Agent Workflow Execution Logic
# -------------------------------------------------------------
if run_button and user_query.strip():
    start_time = time.time()
    
    status_container = st.status("⚡ Running Multi-Agent Workflow...", expanded=True)
    
    try:
        status_container.write("🔧 Initializing Agent Tools & Environment...")
        
        # Tools setup
        search_tool = SerperDevTool() if serper_key else None
        file_tool = FileWriterTool()

        # --- Agent Definitions ---
        status_container.write("🤖 Instantiating Support Agents...")
        
        assistant = Agent(
            role="Senior Support Assistant",
            goal="Provide high-accuracy responses based strictly on established domain knowledge.",
            backstory=(
                "You are a Tier-3 Customer Support Specialist. You deliver clear, empathetic, "
                "and technically precise solutions directly from internal knowledge."
            ),
            llm=selected_model,
            max_iter=max_iter_count,
            verbose=False,
            allow_delegation=False
        )

        researcher_tools = [search_tool] if search_tool else []
        researcher = Agent(
            role="Lead Intelligence Researcher",
            goal="Search the web for real-time accurate information relevant to the user request.",
            backstory=(
                "You are an expert technical intelligence analyst skilled at extracting accurate, "
                "up-to-date factual data from web searches and synthesizing findings."
            ),
            tools=researcher_tools,
            llm=selected_model,
            max_iter=max_iter_count,
            verbose=False,
            allow_delegation=False
        )

        entry_agent = Agent(
            role="Support Log Archivist",
            goal="Compile query outputs into formatted structured logs and write to file storage.",
            backstory=(
                "You are a compliance and logging specialist responsible for auditing, "
                "formatting, and archiving multi-agent outputs into persistent system logs."
            ),
            tools=[file_tool],
            llm=selected_model,
            max_iter=max_iter_count,
            verbose=False,
            allow_delegation=False
        )

        # --- Task Configurations ---
        status_container.write("📋 Assigning Workflow Tasks...")
        
        is_async = (execution_process == "Parallel Execution (Fast)")
        
        task1 = Task(
            description=f"Analyze and answer the user query using internal knowledge:\nQuery: '{user_query}'",
            expected_output="A comprehensive direct knowledge response addressing the core customer request.",
            agent=assistant,
            async_execution=is_async
        )

        task2 = Task(
            description=f"Conduct a targeted web search regarding: '{user_query}'. Synthesize fresh findings.",
            expected_output="A structured summary of up-to-date web findings, links, or recent developments.",
            agent=researcher,
            async_execution=is_async
        )

        task3 = Task(
            description=(
                f"Compile the original query ('{user_query}'), Assistant's Direct Response (Task 1), "
                f"and Researcher's Findings (Task 2).\n\n"
                f"1. Format all sections clearly with headers.\n"
                f"2. Use FileWriterTool to save the output to file '{log_filename}'.\n"
                f"3. Return the complete formatted document."
            ),
            expected_output="A formatted support audit log saved to disk.",
            agent=entry_agent,
            context=[task1, task2],
            output_file=log_filename
        )

        # --- Kickoff Crew ---
        status_container.write("🔄 Executing Multi-Agent Task Graph...")
        
        crew = Crew(
            agents=[assistant, researcher, entry_agent],
            tasks=[task1, task2, task3],
            process=Process.sequential,
            verbose=False
        )

        crew_output = crew.kickoff()
        
        elapsed_time = round(time.time() - start_time, 2)
        status_container.update(
            label=f"✅ Execution Complete in {elapsed_time}s!",
            state="complete",
            expanded=False
        )

        st.success(f"🎉 Workflow successfully processed in **{elapsed_time} seconds**!")

        # --- Execution Metrics Summary ---
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.metric("Total Execution Time", f"{elapsed_time} s")
        with m_col2:
            st.metric("Model Selected", selected_model)
        with m_col3:
            st.metric("Query Length", f"{len(user_query)} chars")
        with m_col4:
            st.metric("Log Saved", "Yes" if os.path.exists(log_filename) else "No")

        st.divider()

        # -------------------------------------------------------------
        # 5. Output Tabs (3 Clean Tabs Only)
        # -------------------------------------------------------------
        tab1, tab2, tab3 = st.tabs([
            "💡 Direct Knowledge Answer",
            "🌐 Web Search Insights",
            "📄 System Log File"
        ])

        with tab1:
            st.markdown("### 👤 Agent 1: Senior Support Assistant Output")
            if hasattr(task1, 'output') and task1.output:
                st.markdown(task1.output.raw)
            else:
                st.info("Task completed successfully.")

        with tab2:
            st.markdown("### 🔍 Agent 2: Lead Intelligence Researcher Output")
            if hasattr(task2, 'output') and task2.output:
                st.markdown(task2.output.raw)
            else:
                st.info("Task completed successfully.")

        with tab3:
            st.markdown("### 📁 Agent 3: Archived File Log Content")
            if os.path.exists(log_filename):
                with open(log_filename, "r", encoding="utf-8") as f:
                    file_content = f.read()
                
                st.code(file_content, language="markdown")
                st.download_button(
                    label=f"📥 Download Log File ({log_filename})",
                    data=file_content,
                    file_name=log_filename,
                    mime="text/plain"
                )
            else:
                st.warning("File log could not be located on disk.")

    except Exception as e:
        status_container.update(label="❌ Execution Failed!", state="error", expanded=True)
        st.error(f"Execution Error: {str(e)}")

elif run_button:
    st.warning("Please enter a customer query before initiating the process.")