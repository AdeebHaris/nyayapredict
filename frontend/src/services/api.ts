const rawApiBase = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api"
).replace(/\/+$/, "");

const API_BASE = rawApiBase.endsWith("/api") ? rawApiBase : `${rawApiBase}/api`;

export interface DurationPredictionInput {
  court: string;
  bench_type: string;
  category: string;
  petitioner_type: string;
  statute_count?: number;
  precedent_citations_count: number;
  procedural_tier_count: number;
  has_interim_stay: number;
  word_count?: number;
}

export interface SettlementRecommendation {
  verdict: string;
  badge: string;
  color: 'emerald' | 'gold' | 'rose' | string;
  reasoning: string;
}

export interface ContributingFactor {
  factor: string;
  weight: string;
  impact: string;
}

export interface DurationPredictionResult {
  optimistic_years: number;
  expected_years: number;
  expected_months: number;
  maximum_delay_years: number;
  estimated_legal_fees_inr: number;
  max_legal_fees_inr: number;
  risk_score: number;
  settlement_recommendation: SettlementRecommendation;
  contributing_factors: ContributingFactor[];
}

export interface OutcomePredictionInput {
  petition_text: string;
  court: string;
  category: string;
}

export interface OutcomePredictionResult {
  win_probability: number;
  status: string;
  summary: string;
  strengths: string[];
  vulnerabilities: string[];
}

export interface PrecedentItem {
  case_id: string;
  court: string;
  category: string;
  bench_type?: string;
  snippet: string;
  full_ratio?: string;
  outcome_label?: number;
  outcome_desc?: string;
  duration_years: number;
  filing_year: number;
  decision_year: number;
  statutes: string;
  similarity_score?: number;  outcome?: string;
  is_win?: boolean;
}

export interface PrecedentSearchResult {
  retrieved_cases: PrecedentItem[];
  legal_analysis: string;
  query_used: string;
  total_returned: number;
  index_size: number;
  rag_enabled: boolean;
}

export interface SearchPrecedentsParams {
  court?: string;
  category?: string;
  query?: string;
  limit?: number;
}

export async function streamPrecedentAnalysis(
  query: string,
  cases: PrecedentItem[],
  onChunk: (chunk:string)=> void,
  signal?: AbortSignal 
): Promise<void>{
  const res = await fetch(`${API_BASE}/precedents/analyze-stream`,{
    method: 'POST',
    headers: { 'Content-Type': 'application/json'},
    body: JSON.stringify({ query, cases }),
    signal
  });
  if(!res.ok) throw new Error("Failed to stream legal analysis");
  if(!res.body) return;

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8")

  while(true){
    const { done, value } = await reader.read();
    if(done) break;
    const text = decoder.decode(value, { stream: true });
    onChunk(text); 
  }
}

export async function predictDuration(formData: DurationPredictionInput): Promise<DurationPredictionResult> {
  const res = await fetch(`${API_BASE}/predict/duration`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(formData)
  });
  if (!res.ok) throw new Error("Failed to predict duration");
  return await res.json();
}

export async function predictOutcome(formData: OutcomePredictionInput): Promise<OutcomePredictionResult> {
  const res = await fetch(`${API_BASE}/predict/outcome`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(formData)
  });
  if (!res.ok) throw new Error("Failed to predict outcome");
  return await res.json();
}

export async function searchPrecedents({ court, category, query, limit = 25 }: SearchPrecedentsParams): Promise<PrecedentSearchResult> {
  const params = new URLSearchParams();
  if (court && court !== "All") params.append("court", court);
  if (category && category !== "All") params.append("category", category);
  if (query) params.append("query", query);
  params.append("limit", limit.toString());

  const res = await fetch(`${API_BASE}/precedents/search?${params.toString()}`);
  if (!res.ok) throw new Error("Failed to fetch precedents");
  return await res.json();
}

export async function fetchCourtStats(): Promise<any> {
  const res = await fetch(`${API_BASE}/courts/stats`);
  if (!res.ok) throw new Error("Failed to fetch court stats");
  return await res.json();
}
