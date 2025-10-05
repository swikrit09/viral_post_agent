# resume_crew.py

import os
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
import pdfplumber
from pylatex import Document, Section, NoEscape
from google_genai import Client
from dotenv import load_dotenv
load_dotenv()

# -------------------- Tools --------------------

class PDFReader(BaseTool):
    """Extract text from PDF resume"""
    def _run(self, pdf_path: str) -> str:
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() + "\n"
        return text

class ResumeAnalyzer(BaseTool):
    """Analyze resume for ATS score and suggestions"""
    def __init__(self, api_key: str):
        self.client = Client(api_key=api_key)

    def _run(self, resume_text: str) -> dict:
        prompt = f"Analyze this resume for ATS compliance, score it, and suggest missing keywords:\n{resume_text}"
        response = self.client.generate(prompt=prompt)
        return response

class JDMatcher(BaseTool):
    """Match resume with job description"""
    def __init__(self, api_key: str):
        self.client = Client(api_key=api_key)

    def _run(self, resume_text: str, job_description: str) -> dict:
        prompt = f"Compare resume with job description and provide a match score and suggestions:\nResume: {resume_text}\nJD: {job_description}"
        response = self.client.generate(prompt=prompt)
        return response

class ResumeOptimizer(BaseTool):
    """Optimize resume based on suggestions"""
    def __init__(self, api_key: str):
        self.client = Client(api_key=api_key)

    def _run(self, resume_text: str, suggestions: str) -> str:
        prompt = f"Optimize the following resume using these suggestions to maximize ATS and JD match:\nResume: {resume_text}\nSuggestions: {suggestions}"
        response = self.client.generate(prompt=prompt)
        return response

class ResumeFormatter(BaseTool):
    """Format resume into LaTeX and generate PDF"""
    def _run(self, resume_text: str, output_path="resume_output.pdf") -> str:
        doc = Document()
        with doc.create(Section("Resume")):
            doc.append(NoEscape(resume_text))
        doc.generate_pdf(output_path.replace(".pdf",""), clean_tex=True)
        return f"PDF generated at: {output_path}"

# -------------------- Agents --------------------

API_KEY = os.getenv("GEMINI_API_KEY")  # Replace with your Google Gemini API key
llm = LLM(model="google/gemini-2.5-pro-exp-03-25:free", api_key=API_KEY)

pdf_reader_agent = Agent(
    role="PDFReader",
    goal="Extract text from PDF resume",
    tools=[PDFReader()],
    llm=llm
)

analyzer_agent = Agent(
    role="ResumeAnalyzer",
    goal="Analyze resume for ATS score and missing keywords",
    tools=[ResumeAnalyzer(api_key=API_KEY)],
    llm=llm
)

matcher_agent = Agent(
    role="JDMatcher",
    goal="Match resume with job description",
    tools=[JDMatcher(api_key=API_KEY)],
    llm=llm
)

optimizer_agent = Agent(
    role="ResumeOptimizer",
    goal="Apply suggestions to maximize ATS score and JD match",
    tools=[ResumeOptimizer(api_key=API_KEY)],
    llm=llm
)

formatter_agent = Agent(
    role="ResumeFormatter",
    goal="Format resume to LaTeX and generate PDF",
    tools=[ResumeFormatter()],
    llm=llm
)

# -------------------- Tasks --------------------

pdf_task = Task(
    name="Read PDF Resume",
    description="Extract text from PDF resume",
    agents=[pdf_reader_agent]
)

analysis_task = Task(
    name="Analyze Resume",
    description="Check ATS score and find missing keywords",
    agents=[analyzer_agent]
)

matching_task = Task(
    name="Match Resume with JD",
    description="Compare resume with job description and provide suggestions",
    agents=[matcher_agent]
)

optimization_task = Task(
    name="Optimize Resume",
    description="Update resume using suggestions to maximize ATS score",
    agents=[optimizer_agent]
)

formatting_task = Task(
    name="Format Resume",
    description="Convert resume to LaTeX and generate PDF",
    agents=[formatter_agent]
)

# -------------------- Crew --------------------

resume_crew = Crew(
    agents=[
        pdf_reader_agent,
        analyzer_agent,
        matcher_agent,
        optimizer_agent,
        formatter_agent
    ],
    tasks=[
        pdf_task,
        analysis_task,
        matching_task,
        optimization_task,
        formatting_task
    ],
    process=Process.sequential,
    verbose=True
)

# -------------------- Run Workflow --------------------

if __name__ == "__main__":
    inputs = {
        "pdf_path": "sample_resume\Swikrit_Resume_HCL.pdf",  # Path to your PDF resume
        "job_description": "Looking for a Python Developer with Machine Learning and AI experience."
    }

    result = resume_crew.kickoff(inputs=inputs)
    print(result)
