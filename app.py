"""
Lexicognition AI - Viva Voce Examiner RAG Pipeline
Complete implementation with multi-layered scoring system
"""

import os
import json
import numpy as np
from typing import List, Dict, Tuple
import requests
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2

# Initialize models
embedding_model = SentenceTransformer('all-mpnet-base-v2')

# Hugging Face API configuration (free inference)
HF_API_URL = "https://api-inference.huggingface.co/models/mistralai/Mixtral-8x7B-Instruct-v0.1"
HF_API_KEY = os.environ.get("HUGGINGFACE_API_KEY", "")  # Optional, works without key but with rate limits


class PDFProcessor:
    """Extract and chunk text from PDF"""
    
    @staticmethod
    def extract_text(pdf_path: str) -> str:
        """Extract text from PDF file"""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
            
            if i + chunk_size >= len(words):
                break
        
        return chunks


class VectorStore:
    """Simple in-memory vector store for RAG"""
    
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
        self.chunks = []
        self.embeddings = None
    
    def add_documents(self, chunks: List[str]):
        """Add documents and compute embeddings"""
        self.chunks = chunks
        self.embeddings = self.embedding_model.encode(chunks)
    
    def similarity_search(self, query: str, k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve top-k most similar chunks"""
        query_embedding = self.embedding_model.encode([query])
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        results = [(self.chunks[i], similarities[i]) for i in top_indices]
        return results


def call_hf_api(prompt: str, max_tokens: int = 1000) -> str:
    """Call Hugging Face inference API"""
    headers = {}
    if HF_API_KEY:
        headers["Authorization"] = f"Bearer {HF_API_KEY}"
    
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.95,
            "return_full_text": False
        }
    }
    
    response = requests.post(HF_API_URL, headers=headers, json=payload)
    
    if response.status_code == 200:
        result = response.json()
        if isinstance(result, list) and len(result) > 0:
            return result[0].get("generated_text", "")
        return str(result)
    else:
        print(f"API Error: {response.status_code} - {response.text}")
        return ""


class QuestionGenerator:
    """Generate viva voce questions from paper"""
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
    
    def generate_questions(self, paper_text: str, num_questions: int = 5) -> List[Dict]:
        """Generate conceptual questions with ground truth"""
        
        prompt = f"""You are a strict viva voce examiner for a research paper. 
Analyze this paper and generate {num_questions} deep conceptual questions.

PAPER CONTENT:
{paper_text[:4000]}  # Limit context

REQUIREMENTS:
1. Questions must be SPECIFIC to this paper (not generic)
2. Test understanding of key concepts, methodologies, results
3. Mix difficulty levels: Understanding, Analysis, Evaluation
4. Ask "Why/How" questions, not just "What"
5. Each question should test a different concept

For each question, also provide:
- The ground truth answer from the paper
- Key concepts that must be mentioned
- The relevant section of the paper

Return JSON format:
[
  {{
    "question": "question text",
    "ground_truth": "correct answer from paper",
    "key_concepts": ["concept1", "concept2"],
    "paper_section": "relevant excerpt from paper"
  }},
  ...
]

Return ONLY the JSON array, no other text."""

        response_text = call_hf_api(prompt, max_tokens=2000)
        
        # Parse JSON response
        try:
            # Remove markdown code blocks if present
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
            
            questions = json.loads(response_text.strip())
            return questions
        except json.JSONDecodeError:
            print("Failed to parse JSON, returning default questions")
            return []


class AnswerEvaluator:
    """Multi-layered answer evaluation system"""
    
    def __init__(self, embedding_model, vector_store):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
    
    def evaluate_answer(self, question: str, user_answer: str, 
                       ground_truth: str, paper_section: str, 
                       key_concepts: List[str]) -> Dict:
        """
        Comprehensive multi-layered scoring
        Returns: {score, is_correct, feedback, breakdown}
        """
        
        # Layer 1: Semantic Similarity (30% weight)
        semantic_score = self._semantic_similarity_score(user_answer, ground_truth)
        
        # Layer 2: LLM Judge (40% weight)
        llm_evaluation = self._llm_judge(question, user_answer, ground_truth, paper_section)
        
        # Layer 3: Fact Verification (20% weight)
        fact_score = self._verify_facts(user_answer, paper_section)
        
        # Layer 4: Concept Coverage (10% weight)
        coverage_score = self._concept_coverage(user_answer, key_concepts)
        
        # Calculate final weighted score
        final_score = (
            semantic_score * 0.3 +
            llm_evaluation['score'] * 0.4 +
            fact_score * 0.2 +
            coverage_score * 10 * 0.1
        )
        
        # Determine correctness (strict threshold)
        is_correct = (
            final_score >= 6.0 and
            fact_score >= 7.0 and
            not llm_evaluation.get('factual_errors', [])
        )
        
        return {
            'score': round(final_score, 1),
            'is_correct': is_correct,
            'feedback': self._generate_feedback(llm_evaluation, is_correct, final_score),
            'breakdown': {
                'semantic_similarity': round(semantic_score, 2),
                'llm_judge': llm_evaluation['score'],
                'fact_verification': round(fact_score, 2),
                'concept_coverage': round(coverage_score, 2)
            },
            'details': llm_evaluation
        }
    
    def _semantic_similarity_score(self, user_answer: str, ground_truth: str) -> float:
        """Calculate semantic similarity using embeddings"""
        user_emb = self.embedding_model.encode([user_answer])
        truth_emb = self.embedding_model.encode([ground_truth])
        
        similarity = cosine_similarity(user_emb, truth_emb)[0][0]
        # Convert to 0-10 scale
        return max(0, min(10, similarity * 10))
    
    def _llm_judge(self, question: str, user_answer: str, 
                   ground_truth: str, paper_section: str) -> Dict:
        """Use Claude as a judge for nuanced evaluation"""
        
        prompt = f"""You are grading a student's answer in a viva voce examination.

QUESTION: {question}

GROUND TRUTH (from the research paper):
{ground_truth}

RELEVANT PAPER SECTION:
{paper_section}

STUDENT'S ANSWER:
{user_answer}

Grade the answer on a scale of 1-10 based on:
1. Factual accuracy (most important)
2. Completeness of explanation
3. Demonstration of deep understanding

If the answer contains factual errors, identify them specifically.
If key points are missing, list them.

Return your response in JSON format:
{{
  "score": <1-10>,
  "reasoning": "<brief explanation>",
  "factual_errors": ["<error1>", "<error2>"],
  "missing_points": ["<point1>", "<point2>"],
  "strengths": ["<strength1>", "<strength2>"]
}}

Return ONLY the JSON, no other text."""

        response_text = call_hf_api(prompt, max_tokens=800)
        
        try:
            # Clean JSON
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
            
            evaluation = json.loads(response_text.strip())
            return evaluation
        except json.JSONDecodeError:
            return {
                'score': 5,
                'reasoning': 'Could not parse evaluation',
                'factual_errors': [],
                'missing_points': [],
                'strengths': []
            }
    
    def _verify_facts(self, user_answer: str, paper_section: str) -> float:
        """Verify factual accuracy using contradiction detection"""
        
        prompt = f"""Check if this student answer contains any factual errors or contradictions.

FACTS FROM PAPER:
{paper_section}

STUDENT'S ANSWER:
{user_answer}

Does the student's answer contain any:
1. Direct contradictions of the paper?
2. Factually incorrect statements?
3. Misrepresentations of the methodology/results?

Return JSON:
{{
  "contains_errors": <true/false>,
  "errors": ["<specific error 1>", "<specific error 2>"],
  "accuracy_score": <1-10>
}}

Return ONLY the JSON."""

        response_text = call_hf_api(prompt, max_tokens=500)
        
        try:
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
            
            result = json.loads(response_text.strip())
            return result.get('accuracy_score', 5)
        except json.JSONDecodeError:
            return 5.0
    
    def _concept_coverage(self, user_answer: str, key_concepts: List[str]) -> float:
        """Check if answer covers key concepts"""
        if not key_concepts:
            return 0.5
        
        user_answer_lower = user_answer.lower()
        mentioned = sum(1 for concept in key_concepts 
                       if concept.lower() in user_answer_lower)
        
        return mentioned / len(key_concepts)
    
    def _generate_feedback(self, llm_eval: Dict, is_correct: bool, score: float) -> str:
        """Generate constructive feedback"""
        if score >= 8:
            feedback = f"✓ Excellent answer! (Score: {score}/10)\n"
            feedback += llm_eval.get('reasoning', '')
        elif score >= 6:
            feedback = f"✓ Good answer (Score: {score}/10)\n"
            feedback += llm_eval.get('reasoning', '')
            if llm_eval.get('missing_points'):
                feedback += f"\n\nYou could also mention: {', '.join(llm_eval['missing_points'][:2])}"
        elif score >= 4:
            feedback = f"⚠ Partially correct (Score: {score}/10)\n"
            feedback += llm_eval.get('reasoning', '')
            if llm_eval.get('missing_points'):
                feedback += f"\n\nMissing key points: {', '.join(llm_eval['missing_points'])}"
        else:
            feedback = f"✗ Incorrect (Score: {score}/10)\n"
            if llm_eval.get('factual_errors'):
                feedback += f"Errors: {', '.join(llm_eval['factual_errors'])}\n"
            feedback += llm_eval.get('reasoning', '')
        
        return feedback


class VivaVoceSystem:
    """Main orchestration class"""
    
    def __init__(self, api_key: str = None):
        if api_key:
            global HF_API_KEY
            HF_API_KEY = api_key
            os.environ["HUGGINGFACE_API_KEY"] = api_key
        
        self.embedding_model = SentenceTransformer('all-mpnet-base-v2')
        self.vector_store = VectorStore(self.embedding_model)
        self.question_generator = QuestionGenerator(self.vector_store)
        self.answer_evaluator = AnswerEvaluator(
            self.embedding_model, self.vector_store
        )
        self.questions = []
        self.results = []
    
    def ingest_paper(self, pdf_path: str):
        """Process PDF and prepare for examination"""
        print(f"📄 Processing PDF: {pdf_path}")
        
        # Extract text
        paper_text = PDFProcessor.extract_text(pdf_path)
        print(f"✓ Extracted {len(paper_text)} characters")
        
        # Chunk for RAG
        chunks = PDFProcessor.chunk_text(paper_text)
        print(f"✓ Created {len(chunks)} chunks")
        
        # Build vector store
        self.vector_store.add_documents(chunks)
        print("✓ Built vector store")
        
        # Generate questions
        print("\n🤔 Generating viva voce questions...")
        self.questions = self.question_generator.generate_questions(paper_text)
        print(f"✓ Generated {len(self.questions)} questions\n")
        
        return self.questions
    
    def conduct_examination(self):
        """Interactive examination loop"""
        print("=" * 60)
        print("VIVA VOCE EXAMINATION")
        print("=" * 60)
        
        for i, q_data in enumerate(self.questions, 1):
            print(f"\n📝 QUESTION {i}/{len(self.questions)}:")
            print(f"{q_data['question']}\n")
            
            # Get user answer
            user_answer = input("Your answer: ").strip()
            
            if not user_answer:
                print("⚠ No answer provided. Moving to next question.\n")
                self.results.append({
                    'question': q_data['question'],
                    'user_answer': '',
                    'score': 0,
                    'is_correct': False
                })
                continue
            
            # Evaluate answer
            print("\n⏳ Evaluating your answer...")
            evaluation = self.answer_evaluator.evaluate_answer(
                question=q_data['question'],
                user_answer=user_answer,
                ground_truth=q_data['ground_truth'],
                paper_section=q_data['paper_section'],
                key_concepts=q_data['key_concepts']
            )
            
            # Show feedback
            print("\n" + "=" * 60)
            print(evaluation['feedback'])
            print("\nScore Breakdown:")
            for component, score in evaluation['breakdown'].items():
                print(f"  • {component.replace('_', ' ').title()}: {score}")
            print("=" * 60)
            
            # Store results
            self.results.append({
                'question': q_data['question'],
                'user_answer': user_answer,
                'evaluation': evaluation
            })
            
            # Wait before next question
            input("\nPress Enter to continue to next question...")
        
        self._show_final_results()
    
    def _show_final_results(self):
        """Display final examination results"""
        print("\n" + "=" * 60)
        print("EXAMINATION COMPLETE - FINAL RESULTS")
        print("=" * 60)
        
        total_score = sum(r['evaluation']['score'] for r in self.results)
        avg_score = total_score / len(self.results) if self.results else 0
        correct_count = sum(1 for r in self.results if r['evaluation']['is_correct'])
        
        print(f"\n📊 Overall Performance:")
        print(f"  • Average Score: {avg_score:.1f}/10")
        print(f"  • Questions Correct: {correct_count}/{len(self.results)}")
        print(f"  • Pass Rate: {(correct_count/len(self.results)*100):.1f}%")
        
        print(f"\n📋 Question-by-Question Breakdown:")
        for i, result in enumerate(self.results, 1):
            status = "✓" if result['evaluation']['is_correct'] else "✗"
            print(f"  {status} Q{i}: {result['evaluation']['score']}/10")


# Example Usage
if __name__ == "__main__":
    # Initialize system
    system = VivaVoceSystem()
    
    # Ingest paper
    pdf_path = "attention_is_all_you_need.pdf"  # Replace with actual path
    questions = system.ingest_paper(pdf_path)
    
    # Print generated questions
    print("\nGenerated Questions:")
    for i, q in enumerate(questions, 1):
        print(f"{i}. {q['question']}")
    
    # Conduct examination
    system.conduct_examination()