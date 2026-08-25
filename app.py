import os
import json
from pypdf import PdfReader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# ==========================================
# 1. SETUP API KEY & MODEL
# ==========================================
# Direct API Key setup
os.environ["GOOGLE_API_KEY"] = "API_KEY_HERE"

# Initialize the Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.2
)

# ==========================================
# 2. HELPER FUNCTIONS (THE AGENTS)
# ==========================================

def extract_pdf_text(pdf_path: str) -> str:
    """Reads the PDF file and turns pages into plain text."""
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    return full_text


def syllabus_agent(raw_text: str) -> dict:
    """Agent 1: Scans text and extracts chapters + topics in clean JSON."""
    prompt = PromptTemplate.from_template("""
    You are an expert syllabus planner. Analyze these lecture notes and extract the main chapters and sub-topics.
    Return ONLY a valid JSON object matching this exact format, with no markdown code blocks:
    {{
      "chapters": [
        {{
          "chapter_title": "Chapter Name",
          "topics": ["Topic 1", "Topic 2"]
        }}
      ]
    }}

    Notes:
    {text}
    """)
    chain = prompt | llm
    # We pass the first 8000 characters to prevent overloading the outline step
    response = chain.invoke({"text": raw_text[:8000]})

    # Handle both string and list-of-blocks content formats
    content = response.content
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )

    # Strip any backticks if the model wraps output in markdown
    clean_json_str = content.strip().replace("```json", "").replace("```", "")
    return json.loads(clean_json_str)


def deep_dive_agent(chapter: str, topic: str, context: str) -> str:
    """Agent 2: Explains a topic in detail and creates a 2-sentence flash brief."""
    prompt = PromptTemplate.from_template("""
    Chapter: {chapter}
    Topic: {topic}
    Lecture Context: {context}

    Your Task:
    1. Write a clear, easy-to-understand explanation for an engineering exam.
    2. At the end, write a 2-sentence summary under the heading '### Flash Brief'.

    Format:
    ### Explanation
    [Your clear explanation with key points/examples]

    ### Flash Brief
    [2-sentence rapid revision summary]
    """)
    chain = prompt | llm
    response = chain.invoke({"chapter": chapter, "topic": topic, "context": context[:3000]})

    content = response.content
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return content


# ==========================================
# 3. MAIN EXECUTION PIPELINE
# ==========================================

def main():
    pdf_filename = "lecture_notes.pdf"

    if not os.path.exists(pdf_filename):
        print(f"❌ Error: Could not find '{pdf_filename}'. Place your PDF in this folder and rename it.")
        return

    print("📖 Step 1: Reading PDF file...")
    raw_text = extract_pdf_text(pdf_filename)

    print("🧠 Step 2: Agent 1 is extracting chapters and topics...")
    syllabus = syllabus_agent(raw_text)
    
    all_flash_briefs = []
    output_filename = "Exam_Master_Guide.md"

    print("✍️ Step 3: Agent 2 is generating deep-dives and chapter recaps...")
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write("# 📚 Master Exam Preparation Guide\n\n")

        for ch in syllabus.get("chapters", []):
            ch_title = ch["chapter_title"]
            f.write(f"## 📖 {ch_title}\n\n")
            chapter_briefs = []

            for topic in ch["topics"]:
                print(f"   -> Processing: [{ch_title}] -> {topic}")
                topic_result = deep_dive_agent(ch_title, topic, raw_text)
                
                f.write(f"### 🔹 {topic}\n")
                f.write(f"{topic_result}\n\n---\n")

                # Grab the Flash Brief portion for the chapter recap
                if "### Flash Brief" in topic_result:
                    brief = topic_result.split("### Flash Brief")[-1].strip()
                    chapter_briefs.append(f"**{topic}:** {brief}")
                    all_flash_briefs.append(f"**[{ch_title} - {topic}]:** {brief}")

            # End of chapter summary
            f.write(f"### 📌 {ch_title} - Quick Recap\n")
            for b in chapter_briefs:
                f.write(f"* {b}\n")
            f.write("\n\n")

        # Global Master Cheat Sheet at the very end
        f.write("\n# ⚡ Master 10-Minute Exam Revision (All Topics)\n\n")
        for b in all_flash_briefs:
            f.write(f"* {b}\n")

    print(f"\n🎉 SUCCESS! Generated your guide in: '{output_filename}'")


if __name__ == "__main__":
    main()