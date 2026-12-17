class DurationService:
    COURT_BASE_YEARS = {
        "Supreme Court of India": 3.2,
        "Delhi High Court": 2.8,
        "Bombay High Court": 3.4,
        "Allahabad High Court": 4.6,
        "Calcutta High Court": 4.1,
        "Madras High Court": 3.1,
        "Karnataka High Court": 2.6,
        "Punjab and Haryana High Court": 3.0,
        "NCLAT": 1.6,
        "NCLT": 1.4,
        "DRAT / DRT": 2.1
    }

    def predict(self, court: str, bench_type: str, category: str, petitioner_type: str,
                statute_count: int = 2, precedent_citations_count: int = 4,
                procedural_tier_count: int = 2, has_interim_stay: int = 0, word_count: int = 2000):
        
        base_years = self.COURT_BASE_YEARS.get(court, 2.8)
        
        # Bench Factor
        bench_factor = 0.0
        if "Division" in bench_type:
            bench_factor = 0.6
        elif "Full" in bench_type:
            bench_factor = 1.3

        # Procedural History Factor
        tier_factor = (procedural_tier_count - 1) * 0.75

        # Interim Stay
        stay_factor = 1.2 if has_interim_stay == 1 else 0.0

        # Citations / Complexity
        citation_factor = min(1.0, precedent_citations_count * 0.05)

        expected = round(base_years + bench_factor + tier_factor + stay_factor + citation_factor, 1)
        optimistic = round(max(0.8, expected * 0.52), 1)
        max_delay = round(expected * 1.85, 1)

        # Financial Fee Modeling (INR)
        min_fee = int(round(expected * 135000 / 10000) * 10000)
        max_fee = int(round(max_delay * 220000 / 10000) * 10000)

        # Risk Score (0 - 100)
        risk = min(96, int(round((expected / 8.0) * 80 + (20 if has_interim_stay == 1 else 0))))

        verdict = "Court-Annexed Mediation: Urgently Recommended" if risk > 65 else "ADR Conciliation Feasibility: Favorable"
        badge = "High Delay Risk" if risk > 65 else "Favorable"
        
        reasoning = (
            f"Given the projected {expected}-year disposal timeline across {court}, structured conciliation via "
            f"Court-Annexed Mediation or Lok Adalat provides an immediate binding decree while eliminating compounding "
            f"advocate retainers (₹{min_fee:,} – ₹{max_fee:,}) and judicial backlogs."
            if risk > 65 else
            f"With an estimated disposal of {expected} years in {court}, pursuing adjudication remains viable, though "
            f"pre-trial conciliation remains advantageous for immediate finality."
        )

        contributing_factors = [
            {
                "factor": f"{court} Pendency Index",
                "weight": "High",
                "impact": f"Bench backlog and roster velocity adds ~{round(base_years * 3.5)} months to scheduling"
            },
            {
                "factor": "Interlocutory Stay Order" if has_interim_stay == 1 else "No Interim Stay Involved",
                "weight": "High" if has_interim_stay == 1 else "Low",
                "impact": "Injunction on decree execution extends appellate stages significantly" if has_interim_stay == 1 else "Unobstructed proceedings facilitate faster final arguments"
            },
            {
                "factor": f"Procedural History ({procedural_tier_count} Tiers)",
                "weight": "Medium",
                "impact": "Multi-tier appeal records require detailed examination of trial court evidence"
            },
            {
                "factor": f"Statutory Complexity ({category})",
                "weight": "Medium",
                "impact": "Special enactments and statutory provisions require division bench scrutiny"
            }
        ]

        return {
            "optimistic_years": optimistic,
            "expected_years": expected,
            "expected_months": int(round(expected * 12)),
            "maximum_delay_years": max_delay,
            "estimated_legal_fees_inr": min_fee,
            "max_legal_fees_inr": max_fee,
            "risk_score": risk,
            "settlement_recommendation": {
                "verdict": verdict,
                "badge": badge,
                "color": "slate",
                "reasoning": reasoning
            },
            "contributing_factors": contributing_factors
        }

duration_service = DurationService()
