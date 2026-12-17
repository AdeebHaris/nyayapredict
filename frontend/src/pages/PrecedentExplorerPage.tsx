import React, { useState, useEffect } from 'react';
import { Search, RefreshCw, ChevronDown, ChevronUp } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { COURTS, CATEGORIES } from '../constants/legalConstants';
import { searchPrecedents, streamPrecedentAnalysis, PrecedentItem, SearchPrecedentsParams } from '../services/api';

const STORAGE_KEY = "nyaya_precedent_search_cache";

const getCachedSearch = () => {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
};

export default function PrecedentExplorerPage(): React.JSX.Element {
  const cached = getCachedSearch();

  const [filters, setFilters] = useState<SearchPrecedentsParams>(cached?.filters || {
    court: "All",
    category: "All",
    query: ""
  });
  const [hasSearched, setHasSearched] = useState<boolean>(cached?.precedents ? true : false);
  const [precedents, setPrecedents] = useState<PrecedentItem[]>(cached?.precedents || []);
  const [loading, setLoading] = useState<boolean>(false);
  const [analyzing, setAnalyzing] = useState<boolean>(false);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [legalAnalysis, setLegalAnalysis] = useState<string>(cached?.legalAnalysis || "");
  const [ragEnabled, setRagEnabled] = useState<boolean>(cached?.ragEnabled || false);
  const [indexSize, setIndexSize] = useState<number>(cached?.indexSize || 0);
  const [searchError, setSearchError] = useState<boolean>(false);

  const toggleExpand = (caseId: string) => {
    setExpandedId(prev => prev === caseId ? null : caseId);
  };

  const handleSearch = async () => {
    setLoading(true);
    setAnalyzing(false);
    setLegalAnalysis("");
    setSearchError(false);
    setHasSearched(true);

    try {
      const result = await searchPrecedents(filters);
      setRagEnabled(result.rag_enabled);
      setIndexSize(result.index_size);

      const cases = result.retrieved_cases || [];
      const mapped: PrecedentItem[] = cases.map(item => ({
        ...item,
        outcome: item.outcome_desc ?? item.outcome ?? "Unknown",
        is_win: item.outcome_label === 1,
      }));

      setPrecedents(mapped);
      setLoading(false);

      try {
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify({
          filters,
          precedents: mapped,
          legalAnalysis: "",
          ragEnabled: result.rag_enabled,
          indexSize: result.index_size
        }));
      } catch (err) {
        console.warn("Storage save failed:", err);
      }

      if (filters.query && filters.query.trim() && mapped.length > 0 && result.rag_enabled) {
        setAnalyzing(true);
        let accumulated = "";
        try {
          await streamPrecedentAnalysis(
            filters.query,
            mapped,
            (chunk) => {
              accumulated += chunk;
              setLegalAnalysis(accumulated);
            }
          );

          try {
            sessionStorage.setItem(STORAGE_KEY, JSON.stringify({
              filters,
              precedents: mapped,
              legalAnalysis: accumulated,
              ragEnabled: result.rag_enabled,
              indexSize: result.index_size
            }));
          } catch (err) {
            console.warn("Storage update failed:", err);
          }
        } catch (err) {
          console.error("Analysis stream error:", err);
        } finally {
          setAnalyzing(false);
        }
      }
    } catch (e) {
      console.error("Search failed:", e);
      setPrecedents([]);
      setSearchError(true);
      setLoading(false);
      setAnalyzing(false);
      try {
        sessionStorage.removeItem(STORAGE_KEY);
      } catch { }
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <div className="flex items-center gap-2.5 flex-wrap">
          <h1 className="text-[17px] font-semibold text-text-heading">
            Precedent Database Search
          </h1>
          <span className="px-2 py-0.5 text-[11px] font-semibold tracking-wide uppercase rounded-full bg-brand-blue/15 text-brand-blue border border-brand-blue/30">
            RAG-Based
          </span>
        </div>
        <p className="text-[12.5px] text-text-muted mt-0.5">
          Retrieval-Augmented Generation (RAG) search over 56,106 High Court and Supreme Court judgments.
        </p>
      </div>

      <div className="panel p-3.5 flex flex-col md:flex-row gap-2.5 items-stretch md:items-center shadow-lg shadow-black/25">
        <div className="flex-1 relative flex items-center">
          <div className="absolute left-3 text-text-muted flex items-center pointer-events-none">
            <Search size={15} />
          </div>
          <input
            type="text"
            className="field-input h-[38px] pl-9 pr-4 text-[13px] bg-app-subtle border-border"
            placeholder="Search keywords, statutory sections (e.g. Sec 138, 166), judicial ratios..."
            value={filters.query || ""}
            onChange={e => setFilters({ ...filters, query: e.target.value })}
            onKeyDown={e => e.key === 'Enter' && handleSearch()}
          />
        </div>

        <div className="w-full md:w-[180px]">
          <select
            className="field-select h-[38px] text-[12.5px] bg-app-subtle"
            value={filters.court || "All"}
            onChange={e => setFilters({ ...filters, court: e.target.value })}
          >
            <option value="All">All Courts</option>
            {COURTS.map(c => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>

        <div className="w-full md:w-[180px]">
          <select
            className="field-select h-[38px] text-[12.5px] bg-app-subtle"
            value={filters.category || "All"}
            onChange={e => setFilters({ ...filters, category: e.target.value })}
          >
            <option value="All">All Categories</option>
            {CATEGORIES.map(c => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>

        <button
          className="btn-submit w-full md:w-[110px] md:min-w-[110px] flex-shrink-0 h-[38px] p-0"
          onClick={handleSearch}
          disabled={loading}
        >
          {loading ? <RefreshCw className="spin" size={13} /> : <Search size={14} />}
          <span>{loading ? 'Searching...' : 'Search'}</span>
        </button>
      </div>

      {(legalAnalysis || analyzing) && (
        <div className="panel p-5 border border-brand-blue bg-gradient-to-br from-indigo-900/10 to-blue-900/5 transition-all">
          <div className="mb-4 pb-3.5 border-b border-brand-blue/25">
            <div className="flex items-center justify-between flex-wrap gap-2 mb-2">
              <div className="flex items-center gap-2.5">
                <div className="w-2 h-2 rounded-full bg-brand-blue shadow-[0_0_10px_#38bdf8] flex-shrink-0" />
                <span className="text-[17px] font-bold text-brand-blue tracking-tight">AI Legal Analysis</span>
                {analyzing && (
                  <span className="text-xs text-brand-blue-light flex items-center gap-1.5 font-normal">
                    <RefreshCw className="spin" size={12} /> Generating opinion...
                  </span>
                )}
              </div>
            </div>

            <div className="text-[12.5px] text-text-muted">
              <span>Synthesized from semantically matched precedents</span>
            </div>
          </div>

          <div className="text-[13px] text-text-main leading-relaxed">
            {legalAnalysis ? (
              <ReactMarkdown remarkPlugins={[remarkGfm]}
                components={{
                  h1: ({ children }) => <h3 className="text-[17px] font-bold text-text-heading mt-5 mb-2.5 pb-1.5">{children}</h3>,
                  h2: ({ children }) => <h4 className="text-[16px] font-bold text-text-heading mt-4 mb-2 pb-1">{children}</h4>,
                  h3: ({ children }) => <h5 className="text-[15.5px] font-bold text-text-heading mt-4 mb-2 pb-1">{children}</h5>,
                  strong: ({ children }) => <strong className="font-extrabold text-text-heading">{children}</strong>,
                  p: ({ children }) => <p className="mb-2.5 text-text-main">{children}</p>,
                  ul: ({ children }) => <ul className="my-2 pl-5 list-disc text-text-main space-y-1">{children}</ul>,
                  ol: ({ children }) => <ol className="my-2 pl-5 list-decimal text-text-main space-y-1">{children}</ol>,
                  li: ({ children }) => <li className="leading-relaxed pl-1">{children}</li>,
                  table: ({ children }) => (
                    <div className="overflow-x-auto my-3 border border-border rounded">
                      <table className="w-full border-collapse text-[12.5px]">{children}</table>
                    </div>
                  ),
                  th: ({ children }) => <th className="px-3 py-2 bg-brand-blue text-[#080a0f] font-semibold text-left border-b border-border">{children}</th>,
                  td: ({ children }) => <td className="px-3 py-2 border-b border-border-muted text-text-main align-top">{children}</td>,
                  hr: () => <hr className="border-none border-t border-border my-5" />,
                  em: ({ children }) => <em className="text-text-main italic">{children}</em>,
                  code: ({ children }) => <code className="bg-app-subtle px-1.5 py-0.5 rounded text-xs text-brand-blue-light font-mono">{children}</code>,
                }}
              >
                {legalAnalysis
                  .replace(/^(\s*)\*\*(\d+\.\s+[^\*\n]+)\*\*/gm, '$1### $2')
                  .replace(/&bull;/gi, '')
                  .replace(/&bold;/gi, '')
                  .replace(/(^|\n)(\s*[-*•]?\s*)\([a-zA-Z\d]+\)\s*/gm, '$1$2')
                  .replace(/•\s*/g, '')}
              </ReactMarkdown>
            ) : (
              <span className="text-text-muted italic">
                Formulating structured legal brief from matching judicial ratios...
              </span>
            )}
          </div>
        </div>
      )}

      {loading && (
        <div className="panel p-10 flex flex-col items-center justify-center gap-3.5 border-dashed border-border bg-app-subtle">
          <RefreshCw className="spin text-brand-blue" size={24} />
          <div className="text-center">
            <p className="text-[13.5px] font-semibold text-text-heading mb-1">
              Retrieving Precedents...
            </p>
            <p className="text-xs text-text-muted">
              Searching vector space across 56,106 High Court and Supreme Court judgments
            </p>
          </div>
        </div>
      )}

      {!loading && precedents.length > 0 && (
        <div className="pt-2">
          <h2 className="text-base font-bold text-text-heading">
            Similar Cases
          </h2>
        </div>
      )}

      <div className="space-y-3">
        {!loading && precedents.length === 0 && (
          <div className="text-center py-12 px-4 text-text-muted text-[13.5px]">
            {searchError ? (
              <span className="text-rose-400">Failed to retrieve information</span>
            ) : hasSearched ? (
              <div>
                <p className="font-semibold text-text-heading text-[14.5px] mb-1.5">
                  No matching precedents found
                </p>
                <p className="text-xs text-text-muted">
                  No judgments matched your query under the selected Court/Category filter. Try setting <strong className="text-text-main">"All Courts"</strong> or <strong className="text-text-main">"All Categories"</strong>.
                </p>
              </div>
            ) : (
              "Enter a query above and click Search to explore the precedent database."
            )}
          </div>
        )}

        {!loading && precedents.map((p, i) => {
          const isExpanded = expandedId === p.case_id;

          return (
            <div
              key={i}
              className={`panel p-4 md:p-5 cursor-pointer transition-all duration-150 ${isExpanded ? 'border-brand-blue bg-app-panel/90 shadow-md' : 'hover:border-border-focus/50'
                }`}
              onClick={() => toggleExpand(p.case_id)}
            >
              <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2 mb-2">
                <div>
                  <h3 className="text-[14px] sm:text-[14.5px] font-bold text-text-heading leading-snug">
                    {p.case_id}
                  </h3>
                  <div className="flex items-center gap-2 mt-1 text-xs text-text-muted flex-wrap">
                    <span className="text-brand-blue font-medium">{p.court}</span>
                    <span>&bull;</span>
                    <span>{p.category}</span>
                    {p.bench_type && (
                      <>
                        <span>&bull;</span>
                        <span className="text-text-dim">{p.bench_type}</span>
                      </>
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-2.5 text-xs flex-shrink-0 self-end sm:self-auto">
                  {p.similarity_score !== undefined && p.similarity_score > 0 && (
                    <span className="text-[11px] text-brand-blue font-semibold bg-brand-blue/10 px-2 py-0.5 rounded">
                      {(p.similarity_score * 100).toFixed(1)}% match
                    </span>
                  )}
                  <div className="flex items-center">
                    <span className={`status-dot ${p.is_win ? 'dot-positive' : 'dot-negative'}`}></span>
                    <span className={`font-semibold ${p.is_win ? 'text-emerald-400' : 'text-rose-400'}`}>
                      {p.outcome}
                    </span>
                  </div>

                  <div className="text-text-dim flex items-center">
                    {isExpanded ? <ChevronUp size={16} className="text-brand-blue" /> : <ChevronDown size={16} />}
                  </div>
                </div>
              </div>

              <div className="bg-app-subtle border-l-2 border-brand-blue px-3.5 py-3 rounded-r my-2.5">
                <div className="mb-1.5">
                  <span className="text-[10.5px] font-semibold text-brand-blue uppercase tracking-wider">
                    Judicial Ratio & Holding
                  </span>
                </div>

                <div className={`relative overflow-hidden transition-all duration-300 ${isExpanded ? 'max-h-[2000px]' : 'max-h-[68px]'
                  }`}>
                  <p className="text-[13px] text-text-main leading-relaxed m-0">
                    "{p.full_ratio || p.snippet}"
                  </p>

                  {!isExpanded && (
                    <div className="absolute bottom-0 left-0 right-0 h-8 bg-gradient-to-b from-transparent to-app-subtle pointer-events-none" />
                  )}
                </div>
              </div>

              <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center text-xs text-text-dim pt-2 border-t border-border-muted gap-1.5">
                <div>
                  Statutes: <strong className="font-mono text-brand-blue-light font-semibold">{p.statutes}</strong>
                </div>
                <div className="font-mono text-text-muted">
                  Timeline: {p.duration_years} yrs ({p.filing_year} &rarr; {p.decision_year})
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
