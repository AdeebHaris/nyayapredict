import os
import pickle
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any, AsyncGenerator
import numpy as np 

logger = logging.getLogger(__name__)

_BASE_DIR   = Path(__file__).resolve().parent.parent.parent
_INDEX_PATH = _BASE_DIR / "ml" / "saved_models" / "precedents" / "precedent_index_v3.faiss"
_META_PATH  = _BASE_DIR / "ml" / "saved_models" / "precedents" / "precedent_metadata_v3.pkl"

_FALLBACK_PRECEDENTS = [
    {
        "case_id": "2021 INSC 842 — M/s Gimpex Pvt Ltd v. Manoj Goel",
        "court": "Supreme Court of India",
        "category": "Commercial & Banking",
        "snippet": "Settlement agreement entered during pendency of Section 138 NI Act proceedings constitutes legally enforceable debt.",
        "full_ratio": "When a settlement agreement is executed between the parties during the pendency of a criminal complaint under Section 138 of the Negotiable Instruments Act, the cheques issued in pursuance of such settlement represent a fresh legally enforceable debt. The mandatory statutory presumption under Section 139 stands fully attracted.",
        "outcome_label": 1,
        "outcome_desc": "Appeal Allowed",
        "duration_years": 4.2,
        "filing_year": 2017,
        "decision_year": 2021,
        "statutes": "Sec 138 & 139 NI Act",
        "bench_type": "Division Bench",
        "similarity_score": 0.0,
    },
]


class PrecedentService:
    def __init__(self):
        self._index = None
        self._meta = None
        self._model = None
        self._loaded = False
        self._groq_async = None

    def _load(self):
        if self._loaded:
            return

        if _INDEX_PATH.exists() and _META_PATH.exists():
            try:
                import faiss 
                self._index = faiss.read_index(str(_INDEX_PATH))

                with open(_META_PATH, 'rb') as f:
                    self._meta = pickle.load(f)

                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)

                self._loaded = True
                logger.info(f"[PrecedentService] FAISS index loaded: {self._index.ntotal:,} vectors.")
            except Exception as e:
                logger.error(f"[PrecedentService] CRITICAL: FAISS index failed to load: {e}")
        else:
            logger.warning(
                "[PrecedentService] FAISS index not found. "
                "Run ml/build_precedent_index.py first. Using fallback data."
            )

        try:
            from groq import AsyncGroq
            api_key = os.getenv("GROQ_API_KEY")
            if api_key:
                self._groq_async = AsyncGroq(api_key=api_key)
                logger.info("[PrecedentService] AsyncGroq client initialized")
            else:
                logger.warning("[PrecedentService] GROQ_API_KEY not set. RAG generation disabled.")
        except Exception as e:
            logger.error(f"[PrecedentService] Groq init failed: {e}")

    def retrieve(
        self,
        query: Optional[str] = None,
        court: Optional[str] = None,
        category: Optional[str] = None,
        k: int = 25
    ) -> List[Dict[str, Any]]:

        self._load()

        if not self._loaded or self._index is None:
            results = _FALLBACK_PRECEDENTS
            if court and court != "All":
                results = [r for r in results if r["court"] == court]
            if category and category != "All":
                results = [r for r in results if r["category"] == category]
            return results[:k]

        if query and query.strip():
            formatted_query = f"search_query: {query.strip()}"
            query_vec = self._model.encode(
                [formatted_query],
                normalize_embeddings=True,
                convert_to_numpy=True
            ).astype(np.float32)

            n_candidates = min(300, self._index.ntotal)
            scores, indices = self._index.search(query_vec, n_candidates)

            seen_ids = set()
            candidates = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:
                    continue
                score_val = round(float(score), 4)
                # Keep matches with positive similarity
                if score_val < 0.20:
                    continue
                
                item = dict(self._meta[idx])
                case_id = item.get("case_id")
                if case_id in seen_ids:
                    continue
                seen_ids.add(case_id)
                
                item["similarity_score"] = score_val
                candidates.append(item)
        else:
            candidates = []
            for item in self._meta:
                if court and court != "All" and item.get("court") != court:
                    continue
                if category and category != "All" and item.get("category") != category:
                    continue
                c = dict(item)
                c["similarity_score"] = 0.0
                candidates.append(c)
                if len(candidates) >= 50:
                    break
        return candidates[:k]

    _retrieve = retrieve

    async def stream_analysis(self, query: str, cases: List[Dict[str, Any]]) -> AsyncGenerator[str, None]:
        """Streams analysis markdown tokens directly from Groq."""
        self._load()
        if not self._groq_async or not cases:
            return

        context_parts = []
        for i, case in enumerate(cases[:5], 1):
            context_parts.append(
                f"[Precedent {i}]\n"
                f"Case: {case.get('case_id')}\n"
                f"Court: {case.get('court')} | Category: {case.get('category')}\n"
                f"Outcome: {case.get('outcome_desc')} | Duration: {case.get('duration_years')} years\n"
                f"Applicable Law: {case.get('statutes')}\n"
                f"Ratio Decidendi: {case.get('full_ratio') or case.get('snippet')}\n"
            )
        context = "\n---\n".join(context_parts)

        system_prompt = (
            "You are NyayaPredict, an expert Indian legal AI assistant trained on "
            "Supreme Court and High Court judgments. You deliver precise, structured "
            "legal opinions grounded strictly in Indian statute and case law. "
            "Do not speculate beyond the provided precedents. "
            "Use formal legal language appropriate for an advocate's brief."
        )

        user_message = (
            f"Legal Query: {query}\n\n"
            f"Retrieved Precedents from Indian Courts:\n\n{context}\n\n"
            "Based on the above precedents, provide a structured legal analysis:\n\n"
            "1. **Legal Position Summary** (2-3 sentences: what the law says on this issue)\n"
            "2. **Key Applicable Statutes & Sections** (bullet list using standard '-' bullets, no (a)/(b) letters)\n"
            "3. **Outcome Assessment** (Favourable / Unfavourable / Contested — with brief reasoning in table)\n"
            "4. **Key Risk Factors** (bullet list of 2-3 risks using standard '-' bullets, no (a)/(b) letters)\n"
            "5. **Recommended Next Steps** (1-2 actionable steps for the advocate)\n"
        )

        try:
            stream = await self._groq_async.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_message},
                ],
                temperature=0.3,
                stream=True,
            )
            async for chunk in stream:
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        except Exception as e:
            logger.error(f"[PrecedentService] Streaming failed: {e}")
            yield f"\n\n*Analysis generation error: {str(e)}*"

    def search(
        self,
        query: Optional[str] = None,
        court: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 25,
    ) -> Dict[str, Any]:
        self._load()
        retrieved_cases = self._retrieve(query, court, category, k=limit)

        return {
            "retrieved_cases": retrieved_cases,
            "legal_analysis": "", 
            "query_used": query or "",
            "total_returned": len(retrieved_cases),
            "index_size": self._index.ntotal if self._loaded and self._index else len(_FALLBACK_PRECEDENTS),
            "rag_enabled": self._groq_async is not None,
        }

precedent_service = PrecedentService()
