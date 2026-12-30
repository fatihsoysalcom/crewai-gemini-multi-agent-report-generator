import os
from crewai import Agent, Task, Crew, Process
from langchain_google_genai import ChatGoogleGenerativeAI

# Ensure Gemini API key is set
# export GEMINI_API_KEY="your-api-key"
if "GEMINI_API_KEY" not in os.environ:
    os.environ["GEMINI_API_KEY"] = "your-gemini-api-key-here"

# Initialize Google Gemini LLM using LangChain integration for CrewAI
# Model choice: gemini-1.5-pro or gemini-1.5-flash
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    verbose=True,
    temperature=0.5,
    google_api_key=os.environ["GEMINI_API_KEY"]
)

# Define the Researcher Agent (Data Collection Role)
researcher = Agent(
    role='Senior Market Research Analyst',
    goal='Gather comprehensive and accurate data on the given topic',
    backstory="""You are an expert researcher with a keen eye for detail. 
    Your job is to fetch the latest insights, trends, and factual data.""",
    verbose=True,
    memory=True,
    llm=llm,
    allow_delegation=False
)

# Define the Writer Agent (Content Creation Role)
writer = Agent(
    role='Technical Content Writer',
    goal='Draft a structured, professional report based on research findings',
    backstory="""You are a skilled technical writer who can transform raw research 
    into engaging, well-formatted, and easy-to-read reports.""",
    verbose=True,
    memory=True,
    llm=llm,
    allow_delegation=False
)

# Target topic for our multi-agent report generator
topic = "The Future of Multi-Agent AI Systems in 2025"

# Task 1: Research the topic
research_task = Task(
    description=f'Research key trends, challenges, and opportunities regarding: {topic}',
    expected_output='A detailed bulleted list of research findings and key insights.',
    agent=researcher
)

# Task 2: Write the final report with Human-in-the-Loop consideration
writing_task = Task(
    description=f'Create a comprehensive professional report about {topic} using the researcher output.',
    expected_output='A fully formatted Markdown report with an introduction, body paragraphs, and conclusion.',
    agent=writer,
    output_file='final_report.md'
)

# Form the Crew with a sequential process
report_crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,
    verbose=True
)

if __name__ == "__main__":
    print("### Starting CrewAI & Gemini Multi-Agent Report Generation ###")
    result = report_crew.kickoff()
    print("\n### Report Generation Complete! Check 'final_report.md' ###")
    print(result)
