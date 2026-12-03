> **6 November 2026 cleanup checkpoint:** The active first-paper research branch now protects future local evidence with `.gitignore`, provides issue/PR templates without Actions, and includes linked public user guidance in a curated preview. The original C1/C2 author-run source reports remain local, immutable and SHA-pinned. **No source license, institutional approval, full-history security scan or completed clean-room release test is asserted.** A compiler-only `sdist` intentionally excludes `paper/` experiment notebooks; a peer-reviewed research artifact will need an independently rights-approved, reproducible source/protocol release rather than merely copying the ordinary Python package. The current GitHub repository is already publicly viewable, which is not permission for redistribution or proof that Git history is clean.
# Source-distribution readiness checklist

> **3 December 2026 licensing update:** The repository owner has replaced the earlier PolyForm licence with the custom [FPGAI Academic Public License 1.0](../LICENSE) for the updated source, preserving [historical PolyForm grants](LICENSING_HISTORY.md). This does not certify institutional, contributor or third-party ownership or approval. The 6 November checkpoint below is a historical record. The original clean-room distribution, history and rights approval gates remain open.

The repository now includes the custom FPGAI Academic Public License 1.0 in the root `LICENSE` file, but publishing it does not prove ownership of or authority to license every file. A separately vetted source/research artifact still requires institutional, contributor and third-party rights review. This checklist does not grant permissions.

## Release-critical gates (currently unresolved)

- [ ] Confirm ownership and obtain written institutional/employer/IP release
      approval for all code, data, generated hardware source and paper-related
      material. Explicitly separate the independent academic compiler from
      any proprietary commercial Morfics or third-party materials.
- [ ] Confirm and document all necessary rights-holder approval for the adopted [FPGAI Academic Public License](../LICENSE), the exact licensed source collection, and any required remediation or separate institutional/contributor terms. The [historical academic distribution option](ACADEMIC_RESEARCH_LICENSE_PROPOSAL.md) is not an additional licence. Noncommercial field-of-use restrictions are not OSI open source.
- [ ] Scan **full Git history, branches and tags**, not just working tree,
      for API keys, passwords, personal data, university NDA material,
      unpublished weights, student contributions, proprietary IP and
      third-party code. Review every flagged historical object; if anything
      must be removed, use a carefully coordinated history rewrite and
      rotate exposed credentials before publication.
- [ ] Audit the dependency and generated-script toolchain license boundaries.
      Vitis/Vivado are proprietary external tools and are **not** bundled.
      Never redistribute vendor binaries, license files, private tool logs,
      unpublished FPGA parts, or derived restricted material.
- [ ] Ensure `build/`, native case outputs, NPZ/PT/ONNX model weights,
      hidden data and test cohorts stay untracked and private, including
      prior commits and release archives.
- [ ] Check private paths, internal URLs, identifiable author/student emails,
      sensitive hosts, hardcoded local home paths, material from NDAs, and
      unpublished research claims in every public document and example.
- [ ] Inspect **the actual wheel and sdist contents**, not only `MANIFEST.in` or the curated source preview. The `src/fpgai_research/experiments/` package contains numerous historical study implementations; decide in a rights-reviewed, dependency-tested step whether they belong in a compiler-only distribution or a separate scholarly artifact. Do not prune them until static/dynamic imports, CLI entry points, reproducibility requirements and package install tests establish no regressions.
- [ ] Run a clean virtualenv installation, targeted and complete tests,
      static/safety checks, reproducible non-native smoke examples,
      and verify no GitHub CI starts licensed HLS tools automatically.
- [ ] Verify public README, quick start, operator support, limitations,
      security policy, community contributions, citation, changelog,
      dataset/source provenance and reproducibility.
- [ ] Obtain explicit authorization before publishing licensed source or changing repository visibility. Passing a script is not licensing approval.

## Local read-only checks

Run:

```bash
python scripts/check_open_source_readiness.py
python scripts/prepare_public_preview.py --plan --profile compiler
python scripts/check_public_docs.py --profile compiler
git status --short
git ls-files
git rev-list --all --count
```

Use an independently reviewed secret/history scanner such as Gitleaks
over **all refs**, not just `HEAD`; scanner invocation/version may vary,
so retain a review record instead of assuming a particular command is
universally available.

For a nonpublishable allowlisted source preview, see [Release preview](RELEASE_PREVIEW.md). A successful documentation link audit cannot establish license ownership, history cleanliness, a safe new repository or scientific validity.\n\nThe script is intentionally fail-closed: local approval details belong
in a gitignored `release-approval.json` (never share it) and a human
must review the complete historical/security/license findings.

## Public release success criteria

A definitive LICENSE approved by every relevant rightsholder; clean history scan,
resolved third-party attribution, full passing source tests, truthful
research limitations, private experimental data excluded from repository
and archives, and the owner's explicit publication authorization.

**Current licensing status (3 December 2026):** The owner has replaced PolyForm with the project-specific FPGAI Academic Public License 1.0 as the root `LICENSE`; prior valid PolyForm rights remain documented. Rights-holder approval, full-history review and independently approved research-source distribution are **not verified**.
