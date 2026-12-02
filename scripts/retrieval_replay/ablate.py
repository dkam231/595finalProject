"""CPU retrieval replay that decouples the BM25 switch into independent factors.

The project's Retriever toggles five behaviours together with ``mode == "bm25"``:
  scorer        bm25 (IDF over routed set) vs global TF-IDF (1-2 grams)
  routing       focused (cross-source routing, prior-close window, news query expansion) vs v1
  mention       drop news chunks whose body lacks a company name / $TICK / TICK.X
  fin_metric    drop financial rows whose metric is not in the routed metric set
  packing       wide pool (candidate_k parents, metric slots) + char budget vs direct greedy top_k
This subclass reads them from ``cfg['retrieval']['ablation']`` and records, for every
cited parent, the first stage at which it is lost. Gold refs are used only for the trace.
"""
from __future__ import annotations

import re
import sys
from datetime import date

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import retrieval as R  # noqa: E402
from data import key_name  # noqa: E402
from evidence_routing import ranking_query, route_evidence  # noqa: E402

DEFAULTS = {"scorer": "bm25", "routing": "focused", "mention": True, "fin_metric": True, "packing": "wide"}


class AblationRetriever(R.Retriever):
    @property
    def financial_as_of(self):
        return False  # This replay reproduces the historical retrieval policies.

    @property
    def keep_partial_sources(self):
        return False

    def __init__(self, cfg, documents=None):
        if documents is None:
            super().__init__(cfg)
        else:  # share one parsed corpus across variants
            self.cfg, self.documents = cfg, documents
            self.identity = "replay"
            self.mode = "lexical"
            self.vectorizer = self.matrix = self.embedder = self.index = None
            self._fields, self._aliases, self._company_pattern = [], {}, None
            from collections import defaultdict
            self._by_company, self._metric_patterns = defaultdict(set), defaultdict(dict)
        self.flags = {**DEFAULTS, **cfg["retrieval"].get("ablation", {})}

    # ---- stage 1: hard filters -------------------------------------------------
    def filter_reason(self, plan, companies, cutoff, index):
        fields, strict = self._fields[index], self.cfg["data"]["strict_temporal"]
        if companies and not (companies & {self._aliases.get(k, k) for k in fields.companies}):
            return "company"
        if plan.sources and fields.source not in plan.sources:
            return "source_route"
        if (strict and (not fields.timestamp or not cutoff)) or (cutoff and (not fields.timestamp or fields.timestamp > cutoff)):
            return "cutoff"
        if plan.span and not plan.span.includes(fields.evidence_date):
            return "date_span"
        prior_close = (plan.prior_close and fields.source == "technical" and "closeprice" in fields.metrics
                       and plan.prior_close.includes(fields.evidence_date))
        if (plan.periods and not plan.span and not plan.as_of and fields.source != "financial"
                and not prior_close and not any(p.includes(fields.evidence_date) for p in plan.periods)):
            return "date_period"
        metric_filter = fields.source == "technical" or (self.flags["fin_metric"] and fields.source == "financial")
        if (metric_filter and fields.metrics and plan.metrics.get(fields.source)
                and fields.metrics.isdisjoint(plan.metrics[fields.source])):
            return "metric"
        return None

    def _candidate_indices(self, plan, companies, cutoff):
        pool = set().union(*(self._by_company.get(n, ()) for n in companies)) if companies else range(len(self.documents))
        return [i for i in sorted(pool) if self.filter_reason(plan, companies, cutoff, i) is None]

    # ---- stage 2: candidate construction ----------------------------------------
    def _candidate(self, plan, companies, index, score):
        saved = self.mode
        # Reuse the project's logic; mention filter and metric_slot coverage are keyed on mode.
        self.mode = "bm25" if (self.flags["mention"] or self.flags["packing"] == "wide") else "lexical"
        try:
            if not self.flags["mention"] and self.flags["packing"] == "wide":
                # Keep metric_slot coverage but skip the article-mention drop.
                pattern, self._company_pattern = self._company_pattern, None
                try:
                    cand = super()._candidate(plan, companies, index, score)
                finally:
                    self._company_pattern = pattern
                return cand
            if self.flags["mention"] and self.flags["packing"] != "wide":
                cand = super()._candidate(plan, companies, index, score)
                if cand is None:
                    return None
                # strip bm25-only metric_slot coverage so direct packing matches the old selector
                cov = frozenset(k for k in cand.coverage if k[0] != "metric_slot")
                return R.Candidate(cand.index, cand.score, cand.metric_fit, cov, cand.rank)
            return super()._candidate(plan, companies, index, score)
        finally:
            self.mode = saved

    def mention_drop(self, plan, companies, index):
        """True when the project's mention rule would discard this news chunk."""
        fields = self._fields[index]
        if fields.source != "sentiment" or not self._company_pattern:
            return False
        matched = companies & {self._aliases.get(k, k) for k in fields.companies}
        if not matched:
            return False
        doc = self.documents[index]
        body = R.article_body(doc["text"])
        mentioned = {self._aliases.get(key_name(m[0]), key_name(m[0])) for m in self._company_pattern.finditer(body)}
        for symbol in doc.get("symbols", []):
            c = self._aliases.get(key_name(symbol))
            if c in matched and re.search(rf"(?:\${re.escape(symbol)}\b|\b{re.escape(symbol)}\.[A-Z]+\b)", body, re.I):
                mentioned.add(c)
        return not (matched & mentioned)

    # ---- search --------------------------------------------------------------
    def build(self):
        if self.flags["scorer"] == "tfidf" and self.vectorizer is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
            self.matrix = self.vectorizer.fit_transform([d["text"] for d in self.documents])
        return {}

    def share_index(self, other):
        self.vectorizer, self.matrix = other.vectorizer, other.matrix
        self._fields, self._by_company, self._aliases = other._fields, other._by_company, other._aliases
        self._company_pattern, self._metric_patterns = other._company_pattern, other._metric_patterns
        self._parent_index = getattr(other, "_parent_index", None)

    def replay(self, query, example, cited, top_k, candidate_k, max_chars):
        if not self._fields:
            self._prepare_routing()
        f = self.flags
        public = {n: example.get(n) for n in ("company", "companies", "task", "period", "cutoff")}
        keys = R.company_keys(public)
        if self._company_pattern:
            keys.update(key_name(m[0]) for m in self._company_pattern.finditer(query))
        companies = {self._aliases.get(n, n) for n in keys}
        focused = f["routing"] == "focused"
        plan = route_evidence(query, public, self._metric_patterns, None, company_count=len(companies), focused=focused)
        if (f.get("ohlc_generic") and "technical" in plan.sources and plan.metrics.get("technical") == {"closeprice"}
                and not re.search(r"\bclos(?:e|ing)\b", query, re.I)):
            plan.metrics["technical"] = {"openprice", "highprice", "lowprice", "closeprice"}
        cutoff = public["cutoff"]
        if plan.as_of and cutoff:
            cutoff = min(cutoff, plan.periods[0].end)
        parent_of = lambda i: self.documents[i].get("parent_id", self.documents[i]["id"])  # noqa: E731
        if not getattr(self, "_parent_index", None):
            self._parent_index = {}
            for i, d in enumerate(self.documents):
                self._parent_index.setdefault(d.get("parent_id", d["id"]), []).append(i)
        cited_idx = {p: self._parent_index[p] for p in cited if p in self._parent_index}
        stage = {p: {"exists": bool(ix)} for p, ix in cited_idx.items()}
        for p in cited:
            stage.setdefault(p, {"exists": False})
        indices = self._candidate_indices(plan, companies, cutoff)
        idx_set = set(indices)
        for p, ix in cited_idx.items():
            reasons = [self.filter_reason(plan, companies, cutoff, i) for i in ix]
            stage[p]["filters"] = "pass" if any(r is None for r in reasons) else sorted(set(reasons))[0]
        ranked_query = ranking_query(query, plan)
        if f["scorer"] == "bm25":
            if focused and "sentiment" in plan.sources:
                ranked_query = " ".join((ranked_query, *[t for k, t in R._NEWS_QUERY_TERMS.items()
                                                          if re.search(rf"\b{k}\b", query, re.I)]))
            scores = R.bm25_scores(ranked_query, [R.article_body(self.documents[i]["text"])
                                                  if self._fields[i].source == "sentiment"
                                                  else self.documents[i]["text"] for i in indices])
        else:
            if focused and "sentiment" in plan.sources:
                ranked_query = " ".join((ranked_query, *[t for k, t in R._NEWS_QUERY_TERMS.items()
                                                          if re.search(rf"\b{k}\b", query, re.I)]))
            scores = ((self.matrix[indices] @ self.vectorizer.transform([ranked_query]).T).toarray().ravel()
                      if indices else [])
        score_of = dict(zip(indices, map(float, scores)))
        candidates = [c for i, s in zip(indices, scores) if (c := self._candidate(plan, companies, i, float(s))) is not None]
        cand_idx = {c.index for c in candidates}
        for p, ix in cited_idx.items():
            live = [i for i in ix if i in idx_set]
            if stage[p].get("filters") != "pass":
                continue
            if any(i in cand_idx for i in live):
                stage[p]["candidate"] = "pass"
            elif f["mention"] and any(self.mention_drop(plan, companies, i) for i in live):
                stage[p]["candidate"] = "mention_filter"
            else:
                stage[p]["candidate"] = "nonpositive_score"
            stage[p]["best_score"] = max(score_of.get(i, 0) for i in live) if live else None
        sizes = {c.index: len(R.format_evidence([self.documents[c.index]])) for c in candidates}
        wide = f["packing"] == "wide"
        if wide:
            pool = self._shortlist(candidates, candidate_k)
        else:
            pool = candidates
        pool_parents = {parent_of(c.index) for c in pool}
        results, covered, chosen, used = [], set(), set(), 0
        for _ in range(min(top_k, len(pool))):
            remaining = [c for c in pool if parent_of(c.index) not in chosen
                         and used + sizes[c.index] + (2 if results else 0) <= max_chars]
            if not remaining:
                break
            best = max(remaining, key=lambda it: (
                len(plan.sources) > 1 and ("source", self._fields[it.index].source) not in covered,
                it.metric_fit, wide and sum(k[0] == "metric_slot" for k in it.coverage - covered),
                len(it.coverage - covered), *it.rank))
            chosen.add(parent_of(best.index))
            covered.update(best.coverage)
            used += sizes[best.index] + (2 if results else 0)
            results.append(best.index)
        prompt_parents = [parent_of(i) for i in results]
        # rank of each cited parent in the full ordering used for selection (pre-budget)
        order = sorted(pool, key=lambda it: (it.metric_fit, *it.rank), reverse=True)
        order_parents = list(dict.fromkeys(parent_of(c.index) for c in order))
        for p in cited:
            s = stage[p]
            if s.get("candidate") == "pass":
                s["pool"] = "pass" if p in pool_parents else "shortlist_cut"
                s["rank_in_pool"] = order_parents.index(p) + 1 if p in order_parents else None
                if s["pool"] == "pass":
                    s["prompt"] = "pass" if p in prompt_parents else "packing_cut"
            s["lost_at"] = next((k for k in ("exists", "filters", "candidate", "pool", "prompt")
                                 if s.get(k) not in (True, "pass")), None)
        return {"plan_sources": plan.sources, "plan_metrics": {k: sorted(v) for k, v in plan.metrics.items() if v},
                "eligible_chunks": len(indices), "candidates": len(candidates), "pool_parents": len(pool_parents),
                "prompt_parents": prompt_parents, "prompt_chars": used,
                "prompt_sources": sorted({self._fields[i].source for i in results}), "cited": stage,
                "cited_recall": sum(p in prompt_parents for p in cited) / len(cited) if cited else None,
                "all_cited": all(p in prompt_parents for p in cited)}
