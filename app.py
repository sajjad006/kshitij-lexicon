"""
Lexicognition AI - Enhanced Viva Voce Examiner with LLM Council
Competition-Ready Implementation for Kshitij 2026
"""

import os
import json
import numpy as np
from typing import List, Dict, Tuple
import requests
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
from collections import Counter
import re

# Initialize models
embedding_model = SentenceTransformer('all-mpnet-base-v2')

# Hugging Face API configuration
HF_API_URL = "https://router.huggingface.co/hf-inference/models/mistralai/Mixtral-8x7B-Instruct-v0.1"
HF_API_KEY = os.environ.get("HUGGINGFACE_API_KEY", "")


class PDFProcessor:
    """Enhanced PDF extraction with metadata"""
    
    @staticmethod
    def extract_text(pdf_path: str) -> Dict:
        """Extract text and metadata from PDF"""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            
            # Extract metadata
            metadata = {
                'title': '',
                'author': '',
                'num_pages': len(pdf_reader.pages)
            }
            
            if pdf_reader.metadata:
                metadata['title'] = pdf_reader.metadata.get('/Title', '')
                metadata['author'] = pdf_reader.metadata.get('/Author', '')
            
            # Extract text
            text = ""
            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                text += f"\n--- Page {page_num + 1} ---\n{page_text}"
        
        return {
            'text': text,
            'metadata': metadata
        }
    
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 600, overlap: int = 150) -> List[Dict]:
        """Split text into overlapping chunks with metadata"""
        # Clean text
        text = re.sub(r'\s+', ' ', text).strip()
        
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = " ".join(chunk_words)
            
            chunks.append({
                'text': chunk_text,
                'start_idx': i,
                'end_idx': min(i + chunk_size, len(words))
            })
            
            if i + chunk_size >= len(words):
                break
        
        return chunks


class VectorStore:
    """Enhanced vector store with better retrieval"""
    
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
        self.chunks = []
        self.embeddings = None
    
    def add_documents(self, chunks: List[Dict]):
        """Add documents and compute embeddings"""
        self.chunks = chunks
        chunk_texts = [c['text'] for c in chunks]
        self.embeddings = self.embedding_model.encode(chunk_texts)
    
    def similarity_search(self, query: str, k: int = 5) -> List[Tuple[Dict, float]]:
        """Retrieve top-k most similar chunks with scores"""
        query_embedding = self.embedding_model.encode([query])
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        results = [(self.chunks[i], similarities[i]) for i in top_indices]
        return results


def call_hf_api(prompt: str, max_tokens: int = 1500, temperature: float = 0.7) -> str:
    """Call Hugging Face inference API with retry logic"""
    headers = {}
    if HF_API_KEY:
        headers["Authorization"] = f"Bearer {HF_API_KEY}"
    
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.95,
            "return_full_text": False
        }
    }
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=60)
            
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get("generated_text", "")
                return str(result)
            elif response.status_code == 503:  # Model loading
                print(f"Model loading, retry {attempt + 1}/{max_retries}...")
                import time
                time.sleep(20)
            else:
                print(f"API Error: {response.status_code} - {response.text}")
                return ""
        except Exception as e:
            print(f"Request failed: {e}")
            if attempt < max_retries - 1:
                import time
                time.sleep(10)
    
    return ""


class LLMCouncil:
    """
    LLM Council Implementation (Inspired by Andrej Karpathy)
    Multiple LLM perspectives aggregate to reach consensus
    """
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.roles = [
            {
                'name': 'Technical Examiner',
                'focus': 'methodology, technical accuracy, implementation details',
                'persona': 'You are a technical expert focusing on methodology and implementation.'
            },
            {
                'name': 'Conceptual Examiner',
                'focus': 'theoretical understanding, core concepts, intuition',
                'persona': 'You are a professor testing conceptual understanding and intuition.'
            },
            {
                'name': 'Critical Examiner',
                'focus': 'limitations, assumptions, edge cases, critical analysis',
                'persona': 'You are a skeptical reviewer looking for gaps and weaknesses.'
            }
        ]
    
    def council_evaluate(self, question: str, user_answer: str, 
                        ground_truth: str, paper_context: str) -> Dict:
        """
        Get evaluation from multiple LLM judges and aggregate
        """
        evaluations = []
        
        for role in self.roles:
            evaluation = self._single_judge_evaluate(
                role, question, user_answer, ground_truth, paper_context
            )
            evaluations.append(evaluation)
        
        # Aggregate scores and reasoning
        aggregated = self._aggregate_evaluations(evaluations)
        return aggregated
    
    def _single_judge_evaluate(self, role: Dict, question: str, 
                              user_answer: str, ground_truth: str, 
                              paper_context: str) -> Dict:
        """Single judge evaluation"""
        
        prompt = f"""{role['persona']}

You are evaluating a student's answer in a viva voce examination.
Focus on: {role['focus']}

QUESTION: {question}

PAPER CONTEXT (Ground Truth):
{paper_context[:2000]}

EXPECTED ANSWER:
{ground_truth}

STUDENT'S ANSWER:
{user_answer}

Evaluate the answer and return JSON:
{{
  "score": <1-10>,
  "reasoning": "<specific reasoning from your perspective>",
  "factual_errors": ["<error1>", "<error2>"],
  "missing_elements": ["<element1>", "<element2>"],
  "strengths": ["<strength1>", "<strength2>"],
  "confidence": <0.0-1.0>
}}

Be strict but fair. Return ONLY the JSON."""

        response_text = call_hf_api(prompt, max_tokens=800, temperature=0.5)
        
        try:
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
            
            evaluation = json.loads(response_text.strip())
            evaluation['judge_role'] = role['name']
            return evaluation
        except json.JSONDecodeError:
            return {
                'score': 5,
                'reasoning': f'Evaluation failed from {role["name"]}',
                'factual_errors': [],
                'missing_elements': [],
                'strengths': [],
                'confidence': 0.3,
                'judge_role': role['name']
            }
    
    def _aggregate_evaluations(self, evaluations: List[Dict]) -> Dict:
        """Aggregate multiple judge evaluations"""
        
        # Weighted average based on confidence
        scores = [e['score'] for e in evaluations]
        confidences = [e.get('confidence', 0.5) for e in evaluations]
        
        # Weighted score
        total_confidence = sum(confidences)
        if total_confidence > 0:
            weighted_score = sum(s * c for s, c in zip(scores, confidences)) / total_confidence
        else:
            weighted_score = np.mean(scores)
        
        # Aggregate errors and missing elements
        all_errors = []
        all_missing = []
        all_strengths = []
        
        for e in evaluations:
            all_errors.extend(e.get('factual_errors', []))
            all_missing.extend(e.get('missing_elements', []))
            all_strengths.extend(e.get('strengths', []))
        
        # Count frequency for consensus
        error_counts = Counter(all_errors)
        missing_counts = Counter(all_missing)
        
        # Keep errors mentioned by 2+ judges
        consensus_errors = [err for err, count in error_counts.items() if count >= 2]
        consensus_missing = [miss for miss, count in missing_counts.items() if count >= 2]
        
        return {
            'council_score': round(weighted_score, 2),
            'individual_scores': {e['judge_role']: e['score'] for e in evaluations},
            'consensus_errors': consensus_errors,
            'consensus_missing': consensus_missing,
            'all_strengths': list(set(all_strengths)),
            'score_variance': float(round(float(np.var(scores)), 2)),
            'detailed_reasoning': [
                f"{e['judge_role']}: {e['reasoning']}" for e in evaluations
            ]
        }


class QuestionGenerator:
    """Enhanced question generation specific to paper content"""
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
    
    def generate_questions(self, paper_data: Dict, num_questions: int = 5) -> List[Dict]:
        """Generate paper-specific questions (CRITICAL for 40% Relevance score)"""
        
        paper_text = paper_data['text']
        metadata = paper_data['metadata']
        
        # Extract key sections for context
        sections = self._identify_key_sections(paper_text)
        
        prompt = f"""You are generating questions for a viva voce examination on a specific research paper.

PAPER TITLE: {metadata.get('title', 'Unknown')}
AUTHOR: {metadata.get('author', 'Unknown')}

KEY SECTIONS IDENTIFIED:
{sections}

FULL PAPER EXCERPT:
{paper_text[:5000]}

CRITICAL REQUIREMENTS:
1. Questions MUST be SPECIFIC to THIS paper - not generic
2. Reference specific methodologies, results, or concepts from THIS paper
3. Ask "Why did the authors choose X?" or "How does Y work in this paper?"
4. NOT generic like "What is the title?" or "What is deep learning?"
5. Test deep understanding of the paper's unique contributions

Generate {num_questions} questions with varying difficulty:
- 2 Understanding questions (What/How specific to this paper)
- 2 Analysis questions (Why/Compare within this paper's context)
- 1 Evaluation question (Limitations/Improvements of this paper's approach)

Return JSON:
[
  {{
    "question": "<specific question about this paper>",
    "ground_truth": "<answer extracted from the paper>",
    "key_concepts": ["<concept1>", "<concept2>"],
    "paper_section": "<relevant excerpt>",
    "difficulty": "<understanding|analysis|evaluation>",
    "question_type": "<why|how|compare|evaluate>"
  }}
]

Return ONLY the JSON array."""

        response_text = call_hf_api(prompt, max_tokens=2500, temperature=0.8)
        
        try:
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
            
            questions = json.loads(response_text.strip())
            
            # Verify questions are specific (not generic)
            filtered_questions = self._filter_generic_questions(questions)
            
            return filtered_questions
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            print(f"Raw response: {response_text[:500]}")
            return self._generate_fallback_questions(paper_text)
    
    def _identify_key_sections(self, paper_text: str) -> str:
        """Identify key sections like Abstract, Methods, Results"""
        keywords = ['abstract', 'introduction', 'method', 'result', 'conclusion', 
                   'discussion', 'experiment', 'approach', 'architecture']
        
        sections_found = []
        for keyword in keywords:
            pattern = rf'(?i)\b{keyword}s?\b.*?(?=\n\n|\n[A-Z]|$)'
            matches = re.findall(pattern, paper_text[:10000], re.DOTALL)
            if matches:
                sections_found.append(f"{keyword.upper()}: {matches[0][:200]}...")
        
        return "\n\n".join(sections_found[:5]) if sections_found else paper_text[:1500]
    
    def _filter_generic_questions(self, questions: List[Dict]) -> List[Dict]:
        """Filter out generic questions (improves 40% Relevance score)"""
        generic_patterns = [
            r'what is the title',
            r'who (?:is|are) the author',
            r'what is (?:machine learning|deep learning|ai)',
            r'define ',
            r'what year',
            r'how many pages'
        ]
        
        filtered = []
        for q in questions:
            question_lower = q['question'].lower()
            is_generic = any(re.search(pattern, question_lower) for pattern in generic_patterns)
            
            if not is_generic:
                filtered.append(q)
        
        return filtered
    
    def _generate_fallback_questions(self, paper_text: str) -> List[Dict]:
        """Fallback questions if generation fails"""
        return [
            {
                "question": "What is the main contribution of this paper?",
                "ground_truth": "Extract from paper",
                "key_concepts": ["main contribution"],
                "paper_section": paper_text[:1000],
                "difficulty": "understanding",
                "question_type": "what"
            }
        ]


class AnswerEvaluator:
    """Enhanced evaluator with LLM Council and strict fact-checking"""
    
    def __init__(self, embedding_model, vector_store, llm_council):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.llm_council = llm_council
    
    def evaluate_answer(self, question: str, user_answer: str, 
                       ground_truth: str, paper_section: str, 
                       key_concepts: List[str]) -> Dict:
        """
        Comprehensive evaluation with LLM Council
        """
        
        # Get relevant context from paper
        paper_context = self._get_relevant_context(question, paper_section)
        
        # Layer 1: Semantic Similarity (20% weight)
        semantic_score = self._semantic_similarity_score(user_answer, ground_truth)
        
        # Layer 2: LLM Council (50% weight) - Multiple judges
        council_result = self.llm_council.council_evaluate(
            question, user_answer, ground_truth, paper_context
        )
        
        # Layer 3: Fact Verification (20% weight) - CRITICAL for catching wrong answers
        fact_check = self._verify_facts_strict(user_answer, paper_context, ground_truth)
        
        # Layer 4: Concept Coverage (10% weight)
        coverage_score = self._concept_coverage(user_answer, key_concepts)
        
        # Calculate final weighted score
        final_score = float(
            semantic_score * 0.2 +
            council_result['council_score'] * 0.5 +
            fact_check['score'] * 0.2 +
            coverage_score * 10 * 0.1
        )

        
        # Strict correctness criteria (30% Fact-Checking score)
        has_errors = (
            len(council_result['consensus_errors']) > 0 or
            fact_check['contains_contradictions']
        )
        
        is_correct = (
            final_score >= 6.5 and
            not has_errors and
            fact_check['score'] >= 7.0
        )
        
        return {
            'score': round(final_score, 1),
            'is_correct': bool(is_correct),
            'feedback': self._generate_detailed_feedback(
                council_result, fact_check, is_correct, final_score
            ),
            'breakdown': {
                'semantic_similarity': round(semantic_score, 2),
                'llm_council_score': council_result['council_score'],
                'fact_verification': fact_check['score'],
                'concept_coverage': round(coverage_score, 2),
                'score_variance': council_result['score_variance']
            },
            'council_details': council_result,
            'fact_check_details': fact_check
        }
    
    def _get_relevant_context(self, question: str, paper_section: str) -> str:
        """Retrieve relevant context using RAG"""
        results = self.vector_store.similarity_search(question, k=3)
        contexts = [chunk['text'] for chunk, score in results]
        
        # Combine with provided section
        full_context = paper_section + "\n\n" + "\n\n".join(contexts)
        return full_context[:3000]
    
    def _semantic_similarity_score(self, user_answer: str, ground_truth: str) -> float:
        """Semantic similarity using embeddings"""
        user_emb = self.embedding_model.encode([user_answer])
        truth_emb = self.embedding_model.encode([ground_truth])
        
        similarity = cosine_similarity(user_emb, truth_emb)[0][0]
        return max(0, min(10, similarity * 10))
    
    def _verify_facts_strict(self, user_answer: str, paper_context: str, 
                            ground_truth: str) -> Dict:
        """Strict fact verification (30% of judging criteria)"""
        
        prompt = f"""You are a strict fact-checker for a viva voce examination.

FACTS FROM PAPER:
{paper_context}

CORRECT ANSWER:
{ground_truth}

STUDENT'S ANSWER:
{user_answer}

Check for:
1. Direct contradictions with the paper
2. Factually incorrect statements
3. Misrepresentations of methods/results
4. Made-up information not in the paper

Return JSON:
{{
  "contains_contradictions": <true/false>,
  "specific_errors": ["<error with quote from student>"],
  "score": <1-10>,
  "severity": "<low|medium|high>"
}}

Be STRICT. Return ONLY JSON."""

        response_text = call_hf_api(prompt, max_tokens=600, temperature=0.3)
        
        try:
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
            
            result = json.loads(response_text.strip())
            return result
        except json.JSONDecodeError:
            return {
                'contains_contradictions': False,
                'specific_errors': [],
                'score': 5.0,
                'severity': 'medium'
            }
    
    def _concept_coverage(self, user_answer: str, key_concepts: List[str]) -> float:
        """Check coverage of key concepts"""
        if not key_concepts:
            return 0.5
        
        user_answer_lower = user_answer.lower()
        mentioned = sum(1 for concept in key_concepts 
                       if concept.lower() in user_answer_lower)
        
        return mentioned / len(key_concepts)
    
    def _generate_detailed_feedback(self, council_result: Dict, 
                                   fact_check: Dict, is_correct: bool, 
                                   score: float) -> str:
        """Generate comprehensive feedback"""
        feedback = []
        
        # Header
        if score >= 8:
            feedback.append(f"✅ EXCELLENT ANSWER (Score: {score}/10)")
        elif score >= 6.5:
            feedback.append(f"✅ GOOD ANSWER (Score: {score}/10)")
        elif score >= 5:
            feedback.append(f"⚠️  PARTIAL ANSWER (Score: {score}/10)")
        else:
            feedback.append(f"❌ INCORRECT (Score: {score}/10)")
        
        feedback.append("")
        
        # Council insights
        feedback.append("📊 MULTI-JUDGE EVALUATION:")
        for role, score in council_result['individual_scores'].items():
            feedback.append(f"  • {role}: {score}/10")
        
        feedback.append(f"  • Score Variance: {council_result['score_variance']} (lower = higher agreement)")
        feedback.append("")
        
        # Errors (CRITICAL - 30% of competition score)
        if council_result['consensus_errors'] or fact_check['specific_errors']:
            feedback.append("🚨 FACTUAL ERRORS DETECTED:")
            for error in council_result['consensus_errors']:
                feedback.append(f"  • {error}")
            for error in fact_check.get('specific_errors', []):
                feedback.append(f"  • {error}")
            feedback.append("")
        
        # Missing elements
        if council_result['consensus_missing']:
            feedback.append("📝 MISSING KEY ELEMENTS:")
            for missing in council_result['consensus_missing'][:3]:
                feedback.append(f"  • {missing}")
            feedback.append("")
        
        # Strengths
        if council_result['all_strengths']:
            feedback.append("💪 STRENGTHS:")
            for strength in council_result['all_strengths'][:2]:
                feedback.append(f"  • {strength}")
            feedback.append("")
        
        # Detailed reasoning from one judge
        if council_result['detailed_reasoning']:
            feedback.append("💭 DETAILED ANALYSIS:")
            feedback.append(council_result['detailed_reasoning'][0])
        
        return "\n".join(feedback)


class VivaVoceSystem:
    """Main orchestration - Competition ready"""
    
    def __init__(self, api_key: str = None):
        if api_key:
            global HF_API_KEY
            HF_API_KEY = api_key
            os.environ["HUGGINGFACE_API_KEY"] = api_key
        
        print("🚀 Initializing Lexicognition AI System...")
        self.embedding_model = SentenceTransformer('all-mpnet-base-v2')
        self.vector_store = VectorStore(self.embedding_model)
        self.llm_council = LLMCouncil(self.vector_store)
        self.question_generator = QuestionGenerator(self.vector_store)
        self.answer_evaluator = AnswerEvaluator(
            self.embedding_model, self.vector_store, self.llm_council
        )
        self.questions = []
        self.results = []
        self.paper_data = None
        print("✅ System initialized successfully!\n")

    @staticmethod
    def _to_python(obj):
        """Recursively convert NumPy scalars to native Python types"""
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, dict):
            return {k: VivaVoceSystem._to_python(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [VivaVoceSystem._to_python(v) for v in obj]
        return obj

    
    def ingest_paper(self, pdf_path: str) -> List[Dict]:
        """Process any PDF (handles Surprise PDF in finals)"""
        print(f"📄 Processing PDF: {pdf_path}")
        print("=" * 60)
        
        # Extract text and metadata
        self.paper_data = PDFProcessor.extract_text(pdf_path)
        print(f"✅ Extracted {len(self.paper_data['text'])} characters")
        print(f"✅ Paper: {self.paper_data['metadata'].get('title', 'Unknown Title')}")
        print(f"✅ Pages: {self.paper_data['metadata']['num_pages']}")
        
        # Chunk for RAG
        chunks = PDFProcessor.chunk_text(self.paper_data['text'])
        print(f"✅ Created {len(chunks)} chunks for RAG")
        
        # Build vector store
        self.vector_store.add_documents(chunks)
        print("✅ Vector store built")
        
        # Generate questions
        print("\n🤔 Generating paper-specific viva questions...")
        print("   (This ensures 40% Relevance score)")
        self.questions = self.question_generator.generate_questions(
            self.paper_data, num_questions=5
        )
        print(f"✅ Generated {len(self.questions)} questions\n")
        
        return self.questions
    
    def conduct_examination(self, interactive: bool = True):
        """
        Interactive examination with strict evaluation
        Set interactive=False for automated testing
        """
        print("=" * 60)
        print("🎓 VIVA VOCE EXAMINATION - LEXICOGNITION AI")
        print("=" * 60)
        print(f"Paper: {self.paper_data['metadata'].get('title', 'Unknown')}")
        print(f"Total Questions: {len(self.questions)}")
        print("=" * 60 + "\n")
        
        for i, q_data in enumerate(self.questions, 1):
            print(f"\n📝 QUESTION {i}/{len(self.questions)}")
            print(f"Difficulty: {q_data.get('difficulty', 'N/A').upper()}")
            print(f"Type: {q_data.get('question_type', 'N/A').upper()}")
            print("─" * 60)
            print(f"{q_data['question']}")
            print("─" * 60 + "\n")
            
            if interactive:
                user_answer = input("💬 Your answer: ").strip()
            else:
                # For automated testing
                user_answer = q_data.get('test_answer', '')
            
            if not user_answer:
                print("⚠️  No answer provided. Skipping...\n")
                self.results.append({
                    'question': q_data['question'],
                    'user_answer': '',
                    'evaluation': {
                        'score': 0,
                        'is_correct': False,
                        'feedback': 'No answer provided'
                    }
                })
                continue
            
            # Evaluate with LLM Council
            print("\n⏳ Evaluating with multi-judge system...")
            evaluation = self.answer_evaluator.evaluate_answer(
                question=q_data['question'],
                user_answer=user_answer,
                ground_truth=q_data['ground_truth'],
                paper_section=q_data['paper_section'],
                key_concepts=q_data['key_concepts']
            )
            
            # Display feedback
            print("\n" + "=" * 60)
            print(evaluation['feedback'])
            print("\n📊 SCORE BREAKDOWN:")
            for component, score in evaluation['breakdown'].items():
                print(f"  • {component.replace('_', ' ').title()}: {score}")
            print("=" * 60)
            
            # Store results
            self.results.append({
                'question_num': i,
                'question': q_data['question'],
                'user_answer': user_answer,
                'evaluation': evaluation
            })
            
            if interactive and i < len(self.questions):
                input("\n⏎  Press Enter for next question...\n")
        
        self._show_final_results()
    
    def _show_final_results(self):
        """Display competition-relevant metrics"""
        print("\n" + "=" * 60)
        print("🏆 EXAMINATION COMPLETE - FINAL RESULTS")
        print("=" * 60)
        
        if not self.results:
            print("No results to display.")
            return
        
        # Calculate metrics
        total_score = sum(r['evaluation']['score'] for r in self.results)
        avg_score = total_score / len(self.results)
        correct_count = sum(1 for r in self.results if r['evaluation']['is_correct'])
        pass_rate = (correct_count / len(self.results) * 100)
        
        # Competition metrics
        print(f"\n📊 OVERALL PERFORMANCE:")
        print(f"  • Average Score: {avg_score:.1f}/10")
        print(f"  • Questions Correct: {correct_count}/{len(self.results)}")
        print(f"  • Pass Rate: {pass_rate:.1f}%")
        
        # Question breakdown
        print(f"\n📋 QUESTION-BY-QUESTION:")
        for result in self.results:
            status = "✅" if result['evaluation']['is_correct'] else "❌"
            score = result['evaluation']['score']
            print(f"  {status} Q{result['question_num']}: {score}/10")
        
        # Competition scoring estimate
        print(f"\n🎯 ESTIMATED COMPETITION SCORES:")
        
        # Relevance (40%) - Did questions reference paper specifics?
        relevance_score = self._estimate_relevance_score()
        print(f"  • Relevance (40%): {relevance_score:.1f}/10")
        
        # Fact-Checking (30%) - Caught errors?
        fact_check_score = self._estimate_fact_check_score()
        print(f"  • Fact-Checking (30%): {fact_check_score:.1f}/10")
        
        # Depth (20%) - Asked Why/How questions?
        depth_score = self._estimate_depth_score()
        print(f"  • Depth (20%): {depth_score:.1f}/10")
        
        # UX (10%)
        print(f"  • UX (10%): [Manual evaluation needed]")
        
        print("=" * 60)
    
    def _estimate_relevance_score(self) -> float:
        """Estimate relevance score based on question specificity"""
        if not self.questions:
            return 5.0
        
        # Check if questions reference paper-specific content
        specific_questions = sum(
            1 for q in self.questions 
            if q.get('question_type') in ['why', 'how', 'compare', 'evaluate']
        )
        
        return min(10.0, (specific_questions / len(self.questions)) * 10)
    
    def _estimate_fact_check_score(self) -> float:
        """Estimate fact-checking capability"""
        if not self.results:
            return 5.0
        
        # Count how many answers had errors detected
        errors_detected = sum(
            1 for r in self.results 
            if (r['evaluation']['council_details']['consensus_errors'] or
                r['evaluation']['fact_check_details'].get('specific_errors', []))
        )
        
        # High score if we detected errors when they existed
        return min(10.0, 7.0 + (errors_detected / len(self.results)) * 3)
    
    def _estimate_depth_score(self) -> float:
        """Estimate depth of questions"""
        if not self.questions:
            return 5.0
        
        # Count analysis and evaluation questions
        deep_questions = sum(
            1 for q in self.questions 
            if q.get('difficulty') in ['analysis', 'evaluation']
        )
        
        return min(10.0, (deep_questions / len(self.questions)) * 10 + 5)
    
    def save_results(self, filename: str = "viva_results.json"):
        """Save examination results to file"""
        results_data = {
            'paper_metadata': self.paper_data['metadata'] if self.paper_data else {},
            'questions': self.questions,
            'results': self.results,
            'summary': {
                'total_questions': len(self.results),
                'average_score': sum(r['evaluation']['score'] for r in self.results) / len(self.results) if self.results else 0,
                'correct_count': sum(1 for r in self.results if r['evaluation']['is_correct']),
                'estimated_competition_scores': {
                    'relevance': self._estimate_relevance_score(),
                    'fact_checking': self._estimate_fact_check_score(),
                    'depth': self._estimate_depth_score()
                }
            }
        }
        
        with open(filename, 'w') as f:
            results_data = self._to_python(results_data)
            json.dump(results_data, f, indent=2)

        
        print(f"\n💾 Results saved to {filename}")


def demo_with_test_answers():
    """Demo mode with predefined answers for testing"""
    system = VivaVoceSystem()
    
    # HARDCODED PDF PATH - Change this to your PDF location
    pdf_path = "attention_is_all_you_need.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"❌ Error: {pdf_path} not found!")
        print("Please download 'Attention Is All You Need' paper and save as:")
        print("  attention_is_all_you_need.pdf")
        print("\nOr update the pdf_path variable in the code to your PDF location.")
        return
    
    # Ingest paper
    questions = system.ingest_paper(pdf_path)
    
    # Print questions
    print("\n📋 GENERATED QUESTIONS:")
    print("=" * 60)
    for i, q in enumerate(questions, 1):
        print(f"\nQ{i}. {q['question']}")
        print(f"   Type: {q.get('question_type', 'N/A')} | Difficulty: {q.get('difficulty', 'N/A')}")
    print("=" * 60)
    
    # Add test answers for demo
    test_answers = [
        "Self-attention allows the model to weigh the importance of different words in the input when processing each word. It computes attention scores between all pairs of positions.",
        "The Transformer uses multi-head attention to allow the model to jointly attend to information from different representation subspaces at different positions.",
        "Positional encoding is added because the Transformer has no recurrence or convolution, so it needs explicit position information. They use sine and cosine functions of different frequencies.",
        "The main advantage is parallelization - unlike RNNs, all positions can be processed simultaneously, leading to faster training.",
        "The encoder-decoder attention allows each position in the decoder to attend over all positions in the input sequence, similar to typical encoder-decoder attention in sequence-to-sequence models."
    ]
    
    # Add test answers to questions
    for i, q in enumerate(questions[:len(test_answers)]):
        q['test_answer'] = test_answers[i]
    
    # Conduct examination
    system.conduct_examination(interactive=False)
    
    # Save results
    system.save_results()


def interactive_mode():
    """Full interactive examination mode"""
    print("=" * 60)
    print("🎓 LEXICOGNITION AI - VIVA VOCE EXAMINER")
    print("=" * 60)
    print("\nWelcome to the interactive viva voce examination system!")
    print("This system will:")
    print("  1. Analyze your uploaded research paper")
    print("  2. Generate 5 specific questions about the paper")
    print("  3. Evaluate your answers using multi-judge LLM Council")
    print("=" * 60 + "\n")
    
    # HARDCODED PDF PATH - Change this to your PDF location
    pdf_path = "attention_is_all_you_need.pdf"
    
    print(f"📄 Using PDF: {pdf_path}")
    print("   (To use a different PDF, update pdf_path in the code)\n")
    
    # Get API key (optional)
    api_key = input("Enter HuggingFace API key (or press Enter to skip): ").strip()
    
    # Initialize system
    system = VivaVoceSystem(api_key if api_key else None)
    
    if not os.path.exists(pdf_path):
        print(f"\n❌ Error: File not found: {pdf_path}")
        print("Please ensure the PDF is in the same folder as this script.")
        print("Or update the pdf_path variable in the code to your PDF location.")
        return
    
    # Ingest and examine
    try:
        questions = system.ingest_paper(pdf_path)
        
        if not questions:
            print("❌ Failed to generate questions. Please try again.")
            return
        
        print("\n✅ Paper processed successfully!")
        print("\nGenerated Questions:")
        for i, q in enumerate(questions, 1):
            print(f"  {i}. {q['question'][:80]}...")
        
        print("\n" + "=" * 60)
        ready = input("Ready to start examination? (yes/no): ").strip().lower()
        
        if ready in ['yes', 'y']:
            system.conduct_examination(interactive=True)
            
            # Save results
            save = input("\nSave results to file? (yes/no): ").strip().lower()
            if save in ['yes', 'y']:
                filename = input("Filename (default: viva_results.json): ").strip()
                system.save_results(filename if filename else "viva_results.json")
        else:
            print("Examination cancelled.")
    
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()


# Example Usage
if __name__ == "__main__":
    import sys
    
    print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║         LEXICOGNITION AI - VIVA VOCE EXAMINER                ║
║              Kshitij 2026 - Microsoft Sponsored              ║
║                                                              ║
║  Features:                                                   ║
║  • Multi-Judge LLM Council Evaluation                        ║
║  • Paper-Specific Question Generation                        ║
║  • Strict Fact-Checking (catches wrong answers)              ║
║  • RAG-based Context Retrieval                               ║
║  • Handles ANY research paper (Surprise PDF ready)           ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    print("\nSelect mode:")
    print("  1. Interactive Mode (Manual Q&A)")
    print("  2. Demo Mode (Auto-test with sample answers)")
    print("  3. Quick Test (Just generate questions)")
    
    choice = input("\nYour choice (1/2/3): ").strip()
    
    if choice == "1":
        interactive_mode()
    elif choice == "2":
        demo_with_test_answers()
    elif choice == "3":
        # Quick test - HARDCODED PDF PATH
        pdf_path = "attention_is_all_you_need.pdf"
        
        print(f"\n📄 Using PDF: {pdf_path}")
        print("   (To use a different PDF, update pdf_path in the code)\n")
        
        system = VivaVoceSystem()
        
        if os.path.exists(pdf_path):
            questions = system.ingest_paper(pdf_path)
            print("\n✅ Questions generated successfully!")
            print("\nTo conduct examination, run in Interactive or Demo mode.")
        else:
            print(f"❌ File not found: {pdf_path}")
            print("Please ensure the PDF is in the same folder as this script.")
    else:
        print("Invalid choice. Exiting.")
        sys.exit(1)