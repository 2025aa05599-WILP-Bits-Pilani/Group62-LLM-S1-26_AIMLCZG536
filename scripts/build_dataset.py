"""Builds instruction_dataset.jsonl for Assignment 1B (Variant 3 - Regulatory Compliance Q&A).

Each pair was written by hand from the BCBS documents listed in data/sources.json.
Responses are short paraphrases (2-3 sentences, >= 30 words), not copied text.
`source` = document id, `type` = factual | procedural | comparative.
The notebook (Part B1) re-checks every pair against the extracted corpus.
"""
import json, pathlib

P = []
def add(src, typ, q, a):
    P.append({"instruction": q, "response": a, "source": src, "type": typ})

# ---------------- bcbs189 : Basel III capital framework ----------------
add("bcbs189", "factual",
    "What minimum capital ratios does Basel III set for CET1, Tier 1 and total capital?",
    "Banks must hold Common Equity Tier 1 of at least 4.5% of risk-weighted assets, Tier 1 capital of at least 6%, and total capital (Tier 1 plus Tier 2) of at least 8%. These minimums apply at all times, before any buffers are added on top.")
add("bcbs189", "procedural",
    "A bank's CET1 ratio has fallen into the capital conservation buffer range. What happens to its dividend and bonus payments?",
    "The buffer is 2.5% of risk-weighted assets in CET1 above the 4.5% minimum. When a bank operates inside that range it is not in breach, but supervisors restrict its distributions: the closer the ratio is to the minimum, the larger the share of earnings it must retain instead of paying out as dividends, buybacks or discretionary bonuses.")
add("bcbs189", "factual",
    "Explain the purpose and size range of the countercyclical capital buffer.",
    "The countercyclical buffer protects the banking sector from periods of excessive aggregate credit growth. National authorities set it between 0% and 2.5% of risk-weighted assets, using the credit-to-GDP gap as a common reference guide, and it is met with CET1 or other fully loss-absorbing capital and released when conditions turn.")
add("bcbs189", "procedural",
    "List the main regulatory deductions a bank applies when calculating Common Equity Tier 1.",
    "Most adjustments are taken from CET1. Key deductions include goodwill and other intangibles, deferred tax assets that depend on future profitability, any shortfall of provisions against expected losses, gains on sale from securitisations, defined benefit pension fund assets, investments in the bank's own shares and reciprocal cross-holdings with other financial institutions.")
add("bcbs189", "comparative",
    "How does Tier 1 capital differ from Tier 2 capital in terms of when each absorbs losses?",
    "Tier 1 is going-concern capital: it absorbs losses while the bank keeps operating, which is why it is dominated by common equity. Tier 2 is gone-concern capital that absorbs losses only at the point of non-viability or in liquidation, protecting depositors and senior creditors after the bank has failed.")
add("bcbs189", "factual",
    "Under Basel III, what conditions must an Additional Tier 1 instrument satisfy regarding maturity, calls and coupons?",
    "Additional Tier 1 instruments must be perpetual with no step-ups or other redemption incentives. The issuer may call them only after at least five years and with prior supervisory approval, and it must have full discretion to cancel coupon or dividend payments without that counting as a default.")
add("bcbs189", "factual",
    "Why did Basel III raise the asset value correlation for exposures to large financial institutions?",
    "The crisis showed that large financial firms were more interconnected than the IRB formula assumed. Basel III therefore applies a 1.25 multiplier to the asset value correlation for exposures to regulated financial institutions with total assets of at least US$100 billion and to all unregulated financial institutions, which raises capital for these exposures.")

# ---------------- bcbs238 : Liquidity Coverage Ratio ----------------
add("bcbs238", "factual",
    "Define the Liquidity Coverage Ratio and its minimum level.",
    "The LCR divides a bank's stock of unencumbered high-quality liquid assets by its total net cash outflows over the next 30 calendar days under a defined stress scenario. Once fully phased in, the ratio must be at least 100%, so the bank can survive a month of acute stress without outside help.")
add("bcbs238", "comparative",
    "Compare Level 1, Level 2A and Level 2B high-quality liquid assets in terms of haircuts and caps.",
    "Level 1 assets such as cash, central bank reserves and zero-risk-weighted sovereign securities take no haircut and have no cap. Level 2A assets take at least a 15% haircut, Level 2B assets take 25% to 50%, and all Level 2 assets together may not exceed 40% of HQLA, with Level 2B limited to 15%.")
add("bcbs238", "factual",
    "Which assets can qualify as Level 2B HQLA and what haircuts apply to them?",
    "Level 2B covers lower-quality liquid assets that national supervisors may choose to recognise. Qualifying residential mortgage-backed securities take a 25% haircut, while corporate debt rated between A+ and BBB- and qualifying common equity shares take a 50% haircut, and the total Level 2B amount is capped at 15% of HQLA.")
add("bcbs238", "procedural",
    "How should a bank calculate expected outflows from retail deposits in the LCR?",
    "The bank splits retail deposits into stable and less stable categories. Stable deposits, which are fully insured and held in transactional or established relationships, get a minimum run-off rate of 5% (3% where the deposit insurance scheme meets extra criteria), while less stable deposits get at least 10%, and these rates are applied to balances over the 30-day horizon.")
add("bcbs238", "factual",
    "Why is there a 75% cap on cash inflows in the LCR calculation?",
    "Total expected inflows may offset at most 75% of total outflows. The cap stops banks from relying only on anticipated receipts to meet liquidity needs, so every bank must still hold a minimum stock of HQLA equal to at least a quarter of its gross stressed outflows.")
add("bcbs238", "procedural",
    "Describe the phase-in timetable for the LCR minimum requirement.",
    "The LCR was introduced on 1 January 2015 with a minimum of 60%. The requirement then rose by ten percentage points each year, to 70% in 2016, 80% in 2017 and 90% in 2018, before reaching the full 100% on 1 January 2019, so banks could build liquidity without disrupting lending.")
add("bcbs238", "factual",
    "Besides the LCR itself, which liquidity monitoring tools does the Basel Committee prescribe for supervisors?",
    "Supervisors are expected to track contractual maturity mismatch, concentration of funding, available unencumbered assets, the LCR by significant currency and market-related indicators. Together these metrics give a wider picture of a bank's cash-flow profile and funding risks than the single ratio can show.")

# ---------------- d295 : Net Stable Funding Ratio ----------------
add("d295", "factual",
    "What does the Net Stable Funding Ratio measure and what is its required level?",
    "The NSFR compares a bank's available stable funding with the stable funding it needs given the liquidity of its assets and off-balance sheet exposures over a one-year horizon. The ratio of available to required stable funding must stay at or above 100% on an ongoing basis.")
add("d295", "comparative",
    "How do the LCR and NSFR differ in purpose and time horizon?",
    "The LCR is a short-term stress test, asking whether a bank holds enough liquid assets to cover 30 days of severe outflows. The NSFR is structural: it looks at a one-year horizon and asks whether long-term and illiquid assets are financed by stable liabilities, which limits over-reliance on short-term wholesale funding.")
add("d295", "procedural",
    "How are available stable funding factors assigned to different liabilities under the NSFR?",
    "Each liability and capital item is multiplied by an ASF factor that reflects its stability. Regulatory capital and liabilities with effective maturity of one year or more get 100%, stable retail and small-business deposits get 95%, less stable ones 90%, short-term funding from non-financial corporates 50%, and other short-term liabilities zero.")
add("d295", "factual",
    "What required stable funding factor applies to unencumbered residential mortgages under the NSFR?",
    "Unencumbered residential mortgages with residual maturity of one year or more that would receive a risk weight of 35% or less under the standardised approach carry a 65% RSF factor. Other performing loans of a year or longer with higher risk weights generally attract 85%.")
add("d295", "comparative",
    "Contrast the required stable funding treatment of cash and central bank reserves with that of Level 2B assets.",
    "Coins, banknotes and central bank reserves carry a 0% RSF factor because they are already fully liquid and need no stable funding. Unencumbered Level 2B assets carry 50%, reflecting that they could only be sold at a meaningful discount in stress, so half of their value must be funded stably.")
add("d295", "factual",
    "From when did the NSFR become a minimum standard?",
    "The Basel Committee set the NSFR to become a minimum standard by 1 January 2018. From that date banks were expected to keep available stable funding at least equal to required stable funding at all times, alongside the already phased-in LCR.")

# ---------------- bcbs270 : Leverage ratio ----------------
add("bcbs270", "factual",
    "How is the Basel III leverage ratio defined and what minimum was tested?",
    "The leverage ratio is Tier 1 capital divided by a non-risk-based exposure measure, expressed as a percentage. The Committee tested a minimum of 3% during the parallel run period, so it acts as a simple backstop to the risk-weighted requirements.")
add("bcbs270", "procedural",
    "Walk me through what goes into the leverage ratio exposure measure.",
    "A bank adds up four components: on-balance sheet exposures, derivative exposures, securities financing transaction exposures and off-balance sheet items. Derivatives use replacement cost plus a potential future exposure add-on, while off-balance sheet items are converted using credit conversion factors subject to a 10% floor.")
add("bcbs270", "factual",
    "Can collateral be used to reduce a bank's leverage ratio exposure?",
    "Generally no: physical or financial collateral, guarantees and other credit risk mitigation cannot be used to reduce on-balance sheet exposures in the leverage measure. A limited exception lets cash variation margin offset derivative replacement cost when strict conditions on settlement and netting are met.")
add("bcbs270", "comparative",
    "Why does the Basel Committee keep a leverage ratio alongside risk-based capital ratios?",
    "Risk-weighted ratios depend on models and risk weights that can understate risk or be gamed. The leverage ratio ignores risk weights, so it restricts excessive balance sheet growth and acts as a safeguard against model error, complementing rather than replacing the risk-based framework.")
add("bcbs270", "procedural",
    "When were banks required to start publicly disclosing their leverage ratio?",
    "Public disclosure of the leverage ratio and its components began on 1 January 2015, using common templates including a summary reconciliation to the balance sheet. Final calibration was to be completed by 2017, with migration to a Pillar 1 requirement from 1 January 2018.")

# ---------------- d424 : Finalising post-crisis reforms ----------------
add("d424", "factual",
    "What is the output floor in the finalised Basel III framework and how is it phased in?",
    "The output floor limits how low internally modelled risk-weighted assets can go: a bank's RWAs must be at least 72.5% of those under the standardised approaches. It starts at 50% in 2022 and rises by five percentage points a year to 70% in 2026, reaching the full 72.5% in 2027.")
add("d424", "factual",
    "Which exposures lose access to the advanced IRB approach under the 2017 reforms?",
    "Advanced IRB can no longer be used for exposures to banks and other financial institutions or to large corporates with consolidated annual revenues above €500 million; those must use foundation IRB. Equity exposures are removed from IRB altogether and move to the standardised approach.")
add("d424", "procedural",
    "How does the revised standardised approach set risk weights for residential mortgages?",
    "Under the general treatment the risk weight depends on the loan-to-value ratio. It runs from 20% for LTV of 50% or less, then 25%, 30%, 40% and 50% across the higher bands, up to 70% when LTV exceeds 100%, replacing the earlier flat 35%.")
add("d424", "procedural",
    "Explain how operational risk capital is calculated under the new standardised approach.",
    "The bank first computes a Business Indicator from its financial statements and applies marginal coefficients of 12%, 15% and 18% across three size buckets to obtain the Business Indicator Component. It then multiplies this by an Internal Loss Multiplier based on its average historical losses, which raises or lowers capital.")
add("d424", "comparative",
    "How does the new operational risk approach compare with the approaches it replaces?",
    "The 2017 framework replaces all previous methods, including the model-based Advanced Measurement Approach, with a single standardised approach. This removes the variability of internal models and makes capital comparable across banks, while the loss multiplier still links requirements to each bank's own loss experience.")
add("d424", "factual",
    "What leverage ratio buffer applies to global systemically important banks?",
    "G-SIBs must hold a leverage ratio buffer equal to 50% of their risk-based higher loss-absorbency requirement, met with Tier 1 capital and held on top of the 3% minimum. A G-SIB that falls short of the buffer faces restrictions on capital distributions such as dividends and bonuses.")
add("d424", "comparative",
    "Compare the SA-CVA and BA-CVA approaches in the revised CVA framework.",
    "The revised framework drops the internal model approach for CVA risk. SA-CVA is a more risk-sensitive sensitivity-based method that needs supervisory approval, while BA-CVA is a simpler formula-based approach; banks with small non-centrally cleared derivative books may instead set CVA capital equal to their counterparty credit risk charge.")

# ---------------- bcbs239 : Risk data aggregation ----------------
add("bcbs239", "factual",
    "How are the 14 BCBS 239 principles grouped?",
    "The principles fall into four groups: overarching governance and infrastructure (principles 1-2), risk data aggregation capabilities (3-6), risk reporting practices (7-11), and supervisory review, tools and cooperation (12-14). The first three groups apply to banks, the last to supervisors.")
add("bcbs239", "procedural",
    "By when did G-SIBs have to comply with BCBS 239 and what about domestic systemic banks?",
    "Banks identified as G-SIBs were expected to meet the principles by the start of 2016. National supervisors were encouraged to apply them to domestic systemically important banks as well, within three years of their designation as D-SIBs.")
add("bcbs239", "comparative",
    "What is the difference between risk data aggregation and risk reporting in BCBS 239?",
    "Aggregation is about the bank's ability to collect and process risk data accurately, completely, on time and adaptably across the group. Reporting is about delivering that information to decision-makers in reports that are accurate, comprehensive, clear, sufficiently frequent and distributed to the right people.")
add("bcbs239", "factual",
    "Which four qualities must a bank's risk data aggregation capabilities show?",
    "Principles 3 to 6 require aggregation to be accurate with strong data integrity, complete across all material risks and entities, timely including during stress, and adaptable so ad hoc requests can be met quickly. Banks are expected to rely mostly on automated rather than manual processes.")
add("bcbs239", "procedural",
    "What governance steps does BCBS 239 expect the board and senior management to take?",
    "The board and senior management should approve the bank's aggregation and reporting framework and make sure it is fully documented and independently validated. They must also ensure that data limitations are understood, resourced and remediated as part of the overall risk management framework.")
add("bcbs239", "factual",
    "What can supervisors do if a bank falls short of the BCBS 239 principles?",
    "Supervisors should review compliance and have tools to require effective and timely remediation. Measures can include higher capital add-ons, limits on risk exposures or new business lines, and cooperation with home or host authorities when the bank operates across borders.")

# ---------------- bcbs230 : Core Principles ----------------
add("bcbs230", "factual",
    "How many Core Principles for Effective Banking Supervision are there and how are they organised?",
    "The 2012 revision contains 29 principles. Principles 1 to 13 cover supervisory powers, responsibilities and functions, while principles 14 to 29 set prudential regulations and requirements that banks themselves must meet.")
add("bcbs230", "procedural",
    "How is a country's compliance with the Core Principles assessed and graded?",
    "Assessors check each principle against essential criteria, which are minimum baseline requirements, and optionally against additional criteria. Each principle is then graded as compliant, largely compliant, materially non-compliant or non-compliant, or marked not applicable where it does not fit the system.")
add("bcbs230", "factual",
    "What preconditions does the Core Principles document list for effective banking supervision?",
    "It lists sound macroeconomic policies, a framework for financial stability policy, well-developed public infrastructure, a clear crisis management and resolution framework, an appropriate level of systemic protection, and effective market discipline. These are outside supervisors' control but strongly affect their effectiveness.")
add("bcbs230", "comparative",
    "Contrast Core Principle 16 with Core Principle 24.",
    "Principle 16 covers capital adequacy, requiring supervisors to set prudent minimum capital that reflects a bank's risks. Principle 24 covers liquidity risk, requiring prudent liquidity requirements and a sound liquidity strategy with contingency funding plans, so the two address solvency and funding respectively.")
add("bcbs230", "factual",
    "Which Core Principle deals with abuse of financial services such as money laundering?",
    "Core Principle 29 requires supervisors to make sure banks have adequate policies and processes, including strict customer due diligence rules, to promote high ethical and professional standards and prevent the bank from being used, intentionally or not, for criminal activities.")
add("bcbs230", "comparative",
    "How does the risk-based supervisory approach in the Core Principles relate to proportionality?",
    "Supervisors are expected to assess each bank's risk profile and systemic importance, then focus resources on where risks are greatest. Proportionality means supervisory intensity and expectations scale with a bank's size, complexity and risk rather than applying identical treatment to every institution.")

# ---------------- d505 : AML / CFT ----------------
add("d505", "procedural",
    "How should a bank organise its three lines of defence against money laundering risk?",
    "The first line is the business units that deal with customers, which must know and apply AML/CFT policies. The second line includes the chief AML/CFT officer and compliance function that monitor and challenge, and the third line is internal audit, which independently evaluates the whole framework.")
add("d505", "procedural",
    "What should a bank's customer acceptance policy and due diligence process include?",
    "The bank should define the risk factors that make a customer higher risk and identify the customer and any beneficial owner, verify their identity from reliable sources and understand the purpose of the relationship. Lower-risk customers can get simplified checks, while higher-risk ones need enhanced due diligence.")
add("d505", "factual",
    "When is enhanced due diligence expected for a customer under the Basel AML guidelines?",
    "Enhanced due diligence applies to relationships the bank assesses as higher risk, such as politically exposed persons and customers or transactions linked to higher-risk jurisdictions. It means gathering more information on the source of funds and wealth, senior management approval and more intensive ongoing monitoring.")
add("d505", "comparative",
    "How do correspondent banking obligations differ from ordinary customer due diligence?",
    "With correspondent banking the bank's customer is another bank, so it must assess the respondent's AML/CFT controls, ownership, management and home supervision rather than an individual's identity. Banks must not open or maintain relationships with shell banks and should take extra care with payable-through accounts.")
add("d505", "factual",
    "If a bank relies on a third party to perform customer due diligence, who remains responsible?",
    "The bank may rely on regulated third parties for parts of customer due diligence, but it keeps ultimate responsibility for knowing its customer. It must be satisfied with the third party's procedures and be able to obtain identification data without delay.")
add("d505", "procedural",
    "How should a banking group manage money laundering risk across its branches and subsidiaries?",
    "The group should apply consolidated AML/CFT risk management with common policies and procedures across all entities, adapted to local law where stricter. Information about customers and transactions should be shared within the group to manage risk, subject to data protection rules.")
add("d505", "factual",
    "What did the July 2020 revision of the Basel AML guidelines add?",
    "The 2020 revision added guidance on interaction and cooperation between prudential and AML/CFT supervisors, including a new annex. It covers information exchange during licensing, ongoing supervision and enforcement actions, at both the domestic and international level.")

out = pathlib.Path(__file__).resolve().parents[1] / "instruction_dataset.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for p in P:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
print(f"wrote {len(P)} pairs -> {out}")
