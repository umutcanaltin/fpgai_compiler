# FPGAI Academic Public Research License 1.0 — proposed terms

> **HISTORICAL DESIGN DRAFT — NO LONGER OPERATIVE.** This draft informed an earlier project-specific [FPGAI Academic Public License 1.0](https://github.com/umutcanaltin/fpgai_compiler/blob/f355ea0193930faacaed790c9b33720e7ffe807f/LICENSE), but the current [root LICENSE](../LICENSE) is **CC BY-NC 4.0**. The below historical design text is **not** CC BY-NC's terms; it cannot add source-release, ShareAlike, or company-wide restrictions to the standard CC licence. See [licensing history](LICENSING_HISTORY.md) for earlier grants.

> **DRAFT — NOT AN OPERATIVE SOFTWARE LICENSE.**
>
> Prepared for legal, institutional and copyright-holder review. These are
> proposed terms for a specifically identified **future** release of FPGAI.
> These historical draft terms do not amend the current [CC BY-NC 4.0 licence](../LICENSE), do not confer any further rights, and cannot revoke
> rights validly granted on earlier copies. This is a custom *source-available,
> noncommercial* licence, **not an OSI-approved open-source licence**.

**Proposed version:** 1.0 (3 December 2026)  
**Actual copyright licensor(s):** [VERIFY AND NAME ALL AUTHORISED RIGHTSHOLDERS]  
**Covered Software and release:** [SPECIFY LICENSED FILES, REPOSITORY TAG AND COMMIT]  
**Effective date:** [AFTER WRITTEN APPROVAL]  
**Commercial-licensing contact:** [APPROVED CONTACT DETAILS]

## Preamble

FPGAI is an academic research compiler. The proposed objective is to
enable researchers, educators and students to study, execute, improve and
share FPGAI source code freely **for noncommercial academic purposes**, while
requiring for-profit entities and commercial product developers to obtain
a separate commercial licence.

This model follows the **academic/noncommercial dual-licensing approach** of
the [OMNeT++ Academic Public License](https://omnetpp.org/intro/license),
including source-sharing and same-licence requirements for modified versions.
The wording here is specific to FPGAI and is not the OMNeT++ licence.

## 1. Definitions

1. **Software:** The original FPGAI Compiler source code and accompanying
   files that are expressly identified in the approved release and that
   the named licensor(s) have authority to license. Excluded third-party
   materials remain under their own respective terms.
2. **Derivative Work:** A work that contains copyright-protected material
   from the Software, whether copied, modified or translated, to the extent
   it qualifies as a derivative work under applicable copyright law.
3. **Noncommercial Academic Purpose:** Independent teaching, learning,
   academic research, scientific validation, reproducibility,
   benchmarking and personal experimentation that is **not undertaken for
   commercial product development, production services or paid customer
   deliverables**.
4. **For-profit Entity:** A company, incorporated commercial entity,
   for-profit research institute or consultant using the Software in
   carrying out its commercial organization or client activities,
   regardless of whether a particular project is self-, industry-,
   government- or publicly funded.
5. **Distribute:** Provide a copy of the Software or a Derivative Work to
   another party, including by making source code or a compiled copy
   publicly available.
6. **Commercial Use:** Any use outside the expressly permitted
   Noncommercial Academic Purpose, including uses in Section 3.

## 2. Grant for noncommercial academic use

Provided that the recipient complies with these conditions, the
authorised licensor grants a worldwide, no-fee, nonexclusive,
nontransferable licence to use the covered Software **solely for a
Noncommercial Academic Purpose**, including:

1. Downloading, examining, installing, compiling and running the Software.
2. Making and using modified versions for permitted research and teaching.
3. Running numerical validation, simulations, compiler experiments and
   noncommercial FPGA design and HLS studies, subject to independent
   third-party and tool licences.
4. Sharing and distributing copies, research forks and modified versions
   **without charging a licence fee**, subject to the source-code,
   notice and same-licence conditions in Sections 4–5.
5. Publishing scientific findings, experiments, benchmark results and
   relevant independently written material, with appropriate research
   citation and attribution.

University staff, students and researchers at nonprofit institutions may
use the Software for a qualifying Noncommercial Academic Purpose.
Ordinary salaries, grants or scholarships do not, on their own, make a
truly independent academic research use commercial. Work done for a
commercial sponsor's proprietary deliverable or product-development
programme is **not** permitted merely because it takes place at a university.

## 3. Commercial use requires a separate licence

The research grant **does not authorize** the following uses without
prior written commercial permission from the relevant rightsholders:

- A For-profit Entity's use of the Software in commercial activities,
  **including its participation in publicly funded, EU-funded or
  government-funded research projects**;
- Developing, testing, optimising or integrating commercial FPGA, CPU,
  GPU, NPU, accelerator, chip, software, SDK, compiler or toolchain
  products using the Software;
- Providing paid engineering, design, consulting, cloud compilation,
  professional services, hosted services or commercial deployment;
- Undertaking confidential or proprietary customer-contracted work,
  including university contracts aimed at commercial deliverables;
- Bundling, selling, sublicensing or licensing the Software or a
  Derivative Work as a commercial product or part of such a product.

**No automatic commercial evaluation period is granted.** The relevant
rightsholders may separately authorize time-limited evaluation in
writing. Applicable statutory exceptions and independent rights remain
unaffected.

## 4. Copying, public research forks and modification

Noncommercial users may reproduce and publicly Distribute unchanged
copies and modified Software for Noncommercial Academic Purposes, subject
to all of the following:

1. Include the complete approved licence terms, all copyright notices,
   author acknowledgements and applicable warranty notices.
2. Identify files that were materially changed and provide a reasonably
   visible modification history, including dates.
3. Make the covered Software and any Derivative Work containing
   copyright-protected FPGAI material available to recipients **under
   this same licence and without additional software licence fees**.
4. Do not impose contractual or technical conditions inconsistent with
   recipients' rights under this licence for permitted noncommercial use.
5. Preserve separate third-party licence notices and satisfy obligations
   for separately licensed components.

An independent work that does not contain protectable FPGAI source or
other licensed material does **not** become a Derivative Work solely
because it is distributed alongside FPGAI or interoperates through a
documented interface. Legal review is required for borderline cases.

This reciprocal requirement supports openly shareable *academic* forks,
not commercial exploitation. Commercial users still need a separate
licence even if the source is publicly accessible.

## 5. Compiled copies and corresponding source

If a recipient distributes a compiled or executable form containing
covered FPGAI Software or a Derivative Work for a permitted noncommercial
purpose, the recipient must also provide recipients access, without a
source licence fee, to the complete corresponding source code of the
covered software or work, including applicable build and interface
files needed to modify the covered portion.

The corresponding source may accompany the compiled distribution or be
made available from an explicitly identified, reasonably accessible
distribution location, for as long as that distribution is offered.

This section does **not** compel publication of proprietary third-party
tools or vendor IP that the distributor lacks rights to provide.
Where compliance would require unauthorized disclosure of third-party
material, the compiled derivative should not be distributed.

## 6. Generated HLS, RTL, FPGA and other outputs

Executing FPGAI for **commercial design or engineering** is Commercial
Use even if the user does not distribute FPGAI itself.

A generated HLS/RTL/FPGA artifact is **not automatically a Derivative
Work** merely because it was created by running a compiler. Whether a
particular output contains protected FPGAI templates, code or other
copyrightable material must be assessed separately.

Where an output contains covered protected source, distribution of that
material requires compliance with the applicable copyright licence and
any other third-party terms. Independently authored designs and
scientific findings remain subject to their own ownership and rights.

Nothing here sublicenses AMD/Xilinx Vitis, Vivado, FPGA IP blocks,
datasets, models, model weights, hardware vendor libraries or other
third-party content.

## 7. Attribution and scientific integrity

Distributions must retain accurate authorship and copyright notices.
Academic publications should cite the relevant source release and
associated scholarly paper when scientifically relevant.

Users must distinguish functional correctness, source-level contracts,
C simulation, HLS resource/timing estimates, implementation signoff and
physical board measurements. This clause does not impose any publication
approval requirement on independently produced research findings.

## 8. Intellectual property and reserved rights

The licensor grants only rights it owns or is authorized to license.
No additional trademark or endorsement rights are granted. A
noncommercial patent permission, if needed, must be specified in a
final professionally reviewed version; **no additional patent rights are
promised by this draft**.

The licensor(s) may offer separate commercial licences on different
terms. No licensee receives an entitlement to a commercial licence,
commercial support, updates or specific pricing.

## 9. Compliance and termination

Subject to mandatory law and final legal review, a recipient that
breaches the approved licence must cease the noncompliant use.
The final licence should provide a written notice and cure procedure
for remediable first-time breaches; recipients that already hold valid
rights should retain the protection that applicable law and any
separate agreements require.

**Final breach, cure, termination, survival and jurisdiction clauses
remain to be approved by qualified counsel.**

## 10. Disclaimer

Any approved release would be provided **AS IS**, without warranties
to the maximum extent applicable law permits. The eventual limitation
of liability, dispute resolution and governing-law terms require
actual licensor and legal approval; this proposal alone is not
legally complete.

## 11. Earlier licence grants

The repository has already publicly published **PolyForm Noncommercial
License 1.0.0**. Changing the licence for an identified future version
does not retroactively revoke rights already validly granted to
recipients of earlier versions. Nor can a new licence extinguish any
independent statutory rights or third-party permissions.

## 12. Conditions before adoption

- [ ] Verify copyright ownership of the exact source inventory and
  obtain all necessary institutional, employer, contributor and
  third-party permissions, including Radboud if applicable.
- [ ] Decide whether universities performing industry-contracted work,
  for-profit project partners and commercially sponsored research are
  sufficiently distinguished by this definition.
- [ ] Have qualified counsel review the actual noncommercial grant,
  reciprocal public research distribution, generated hardware rules,
  patents, warranty, liability, termination and governing law.
- [ ] Confirm the rightsholders, authoritative copyright and third-party
  notices, commercial-licensing contact and approved release/tag.
- [ ] Audit repository Git history, credentials, confidential information,
  packaged files, dependencies and embedded vendor material.
- [ ] Address existing PolyForm recipients and earlier valid grants.
- [ ] Obtain explicit publication approval; only then adopt a final
  root `LICENSE` for the authorised future release and update README,
  NOTICE, source packages and research-paper artifact statement.

**This document is a proposal, not a licence for the current source
tree. Do not rename or merge it as the operative root LICENSE without
completing the approval process.**
