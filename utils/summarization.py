import google.generativeai as genai
import json
import re
from datetime import datetime

def initialize_gemini(api_key):
    """Initialize Gemini model"""
    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.0-flash")  # Using flash for faster processing

def generate_summary_prompt(transcript_json):
    """Generate the prompt for summarization"""

    # version-01 | add prompt on XML or makrup lang to get best out comes 
    prompt = f"""
        You are an expert educational content analyst and summarizer.

        Your task is to analyze a transcript JSON (list of time-stamped text segments) and generate a detailed, structured JSON summary suitable for LMS (Learning Management System) display for students of Classes 10–12 preparing for JEE and NEET.

        Maintain the following structure and keys exactly:

        1. "overall_summary" → an object containing:
            - "summary_title": a short, meaningful title summarizing the entire lecture (student-friendly, suitable as video title).
            - "summary_text": a 3–4 paragraph overall summary describing the lecture in a clear, engaging tone.

        2. "starting_build_up" → describe how the session begins, what motivation or context is given, and what students will learn.

        3. "end_summary" → a concise wrap-up highlighting the final concepts, conclusions, or takeaways.

        4. "chapters" → a list of objects, each containing:
            - "chapter_title"
            - "start_time"
            - "end_time"
            - "summary_text": a natural paragraph summarizing what the chapter covers.
            - "description"

        5. "tags" → 8–12 short topic keywords or phrases representing the key concepts.

        6. "Q&A" → 6–10 question–answer pairs that test understanding of the topic.
        - Include both conceptual and numerical questions.
        - Include 3–4 numerical or problem-based questions suitable for JEE/NEET.
        - Answers should be clear and accurate.

        Stylistic Instructions:
        - Write in a smooth, educational tone suitable for LMS.
        - **Always output valid JSON only** (no text outside the JSON).
        - When representing **mathematical or physics equations**, use LaTeX-style markup inside `$$...$$` (e.g., `"F = ma"` → `"$$F = ma$$"`).
        - When representing **chemical formulas or equations**, use subscript/superscript HTML markup (e.g., `"H₂O"` → `"H<sub>2</sub>O"`, `"Na⁺"` → `"Na<sup>+</sup>"`).
        - For **biological terms**, you may italicize species names or key biological terms using `<i>...</i>` where appropriate.
        - Ensure the JSON is clean, properly escaped, and parsable.

        Transcript:
        """
    
    return f"{prompt}\n{json.dumps(transcript_json)}"

def generate_summary(transcript_json, model, api_key):
    """Generate summary using Gemini"""
    prompt = generate_summary_prompt(transcript_json)
    
    try:
        response = model.generate_content(prompt)
        
        # Try parsing output as JSON
        try:
            result_json = json.loads(response.text)
        except Exception:
            # If direct parsing fails, try to extract JSON
            cleaned = re.search(r'\{[\s\S]*\}', response.text)
            if cleaned:
                result_json = json.loads(cleaned.group(0))
            else:
                result_json = {"error": "Could not parse JSON", "raw_output": response.text}
        
        # Add metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        enhanced_json = {
            "generated_timestamp": timestamp,
            "summary_data": result_json
        }
        
        return enhanced_json
        
    except Exception as e:
        return {"error": f"Generation failed: {str(e)}"}