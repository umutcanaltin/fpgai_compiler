# FPGAI licensing strategy — decision for rights-holder review

**Status:** Evaluation only (3 December 2026). The repository's **operative root `LICENSE` remains PolyForm Noncommercial 1.0.0**. This document and the proposed [FPGAI Academic Research and Noncommercial Source Licence 1.0](FPGAI_ACADEMIC_RESEARCH_NONCOMMERCIAL_LICENSE_1_0_DRAFT.md) **do not change existing permission**.

## Goal

Allow independent non-commercial academic research, reproducibility,
teaching and internal experimentation while requiring separately negotiated
permission for companies to use the compiler for commercial R&D,
engineering, consulting, hardware products and production deployment.

## Three choices

| Model | Recognition | University/company-sponsored academic work | Public sharing / forks | Company product R&D |
|---|---|---|---|---|
| Current [PolyForm Noncommercial 1.0.0](../LICENSE) | Standardized, SPDX identifier | Expressly permits educational/public research organizations even when commercially funded | Allowed for noncommercial permitted purposes under official terms | Typically outside the grant, except applicable special permissions |
| [PolyForm Strict 1.0.0](https://polyformproject.org/licenses/strict/1.0.0) | Standardized, SPDX identifier | Same broad educational/public-research organization exception | More restrictive: no general public source redistribution or modifications | Typically outside permitted grant |
| [Proposed FPGAI research-only licence](FPGAI_ACADEMIC_RESEARCH_NONCOMMERCIAL_LICENSE_1_0_DRAFT.md) | Custom, unreviewed, no standard SPDX ID | Qualifies by the **actual project purpose**, not university status alone; customer-product work excluded | Only within identified research collaboration without separate permission | Explicitly excluded; separate written permission required |

### Caveats

- The custom draft is more restrictive, but is **less recognized, less interoperable and legally untested**. It may make paper replication, community contributions and public academic forks substantially harder. No bespoke licence should be described as 'PolyForm' or as OSI open source.
- The current PolyForm licence **already granted permissions** for prior versions, to the extent issued by actual rightsholders. Changing a future release's terms does not automatically revoke those permissions or prevent someone from using an old noncommercial version.
- Any restriction on generated FPGA artifacts must distinguish (a) the purpose for which the licensed compiler is run from (b) separately copyrighted/non-derivative output. A copyright licence does not automatically assert ownership in independent hardware designs.
- This proposed model must not purport to license third-party AMD/Vivado tools, institutional IP, contributor code or model weights. Determine and verify the actual copyright holders.
- The proposed wording needs professional review for termination, patent rights, commercial sponsorship ambiguity, disputes, user rights and governing law. A business/commercial license and commercial contact must be created separately.
- A standard licence cannot simply be rewritten to impose more restrictions while retaining its name/SPDX identity. If the team prefers a familiar licence with broader academic reuse, keep the official PolyForm terms unchanged.

## Before replacing `LICENSE`

1. Decide whether strict *research-only and no public forks* is the intended policy. Public availability alone does not require public redistribution rights.
2. Consult relevant rights holders/institution, including any employer ownership or contributor agreements; obtain written authority for the **identified future release**.
3. Review the draft with qualified software-licensing counsel, including what can legally be prohibited and what permission has already been granted under earlier versions.
4. Inventory the exact code, docs and generated assets covered and remove unrelated institutional/commercial/third-party IP.
5. Add accurate owner notices, approved licence name, effective date, scope, commercial contact and finalized terms.
6. Only after approvals, replace root `LICENSE` on an authorized future release and update README, NOTICE, source archives and research-paper artifact statement consistently.

## Authoritative references

- [Current official PolyForm Noncommercial 1.0.0 terms](https://polyformproject.org/licenses/noncommercial/1.0.0)
- [PolyForm Strict 1.0.0 terms](https://polyformproject.org/licenses/strict/1.0.0)
- [PolyForm license text repository](https://github.com/polyformproject/polyform-licenses)
- [Current rights and permissions record](LICENSE_DECISION.md)
- [Release and rights checklist](OPEN_SOURCE_RELEASE_CHECKLIST.md)
