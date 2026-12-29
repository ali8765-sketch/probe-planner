# AGENTRA 2K26 project selection

Reviewed on 27 December 2026. The [schedule](https://agentra-2k26.devpost.com/details/dates) lists the submission cutoff as 12 February 2027 at 18:30 in Berlin. The [competition rules](https://agentra-2k26.devpost.com/rules) give 25 points each to innovation and technical implementation, 20 each to impact and functionality, and 10 to presentation and documentation. The [submission page](https://agentra-2k26.devpost.com/) asks for code, a working prototype, a presentation and a two- to five-minute demo. The plan uses screen recordings with English captions. The public rules do not explicitly confirm individual entry.

The [AGENTRA project gallery](https://agentra-2k26.devpost.com/project-gallery) was unpublished during review. Public entries from related events serve as comparisons. Project-page metrics are the authors' reported results.

## What the public work changes

| Candidate | Closest work found | Distinct result to demonstrate | Main concern |
| --- | --- | --- | --- |
| Probe Planner | [December 2026 sequential diagnosis benchmark](https://arxiv.org/abs/2612.22815), [benchmark implementation](https://github.com/kataph/Diagnostic-Assistant-Demo), [Groundwork on Devpost](https://devpost.com/software/groundwork-1bv64q) | Use recorded physical test-rig measurements to show which channel an agent selects next, how many readings it needs and when it runs out of evidence. | Diagnosis and active testing already exist. The measured comparison against fixed policies is central to the contribution. |
| Chart Audit | [ETV-bench](https://arxiv.org/abs/2612.08144), [VisAudit](https://arxiv.org/abs/2610.02399), [ChartCheck](https://aclanthology.org/2024.findings-acl.828/) | Link a source-table cell to a specific bar and show the discrepancy between the printed label and the value encoded by the pixels. | Recent work already tests closely related verification. Prove the targeted second read improves a concrete task before expanding beyond bar charts. |
| Active visual kit inspection | [ActiveInspect](https://devpost.com/software/activeinspect), [InspectAI](https://devpost.com/software/inspectai-idc8lb), [OWA-LAD](https://arxiv.org/abs/2612.04956), [MVTec LOCO AD](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad) | Ask for a specific additional view only when it can resolve a stated inventory ambiguity. | Generic retakes, quality gates and defect reports overlap heavily with existing projects. |
| Building-energy advice with a causal check | [CityLearn](https://github.com/citylearn-project/CityLearn), [BOPTEST](https://github.com/ibpsa/project1-boptest) | Test whether checking a proposed action in a building simulation reduces comfort violations at comparable energy use. | More setup and stronger validation needs for a solo demo. |

[PInVerify](https://arxiv.org/abs/2605.30639) is a useful caution for the vision branch. Its authors did not observe reliable gains from the active viewpoint strategies they tested. A retry or more elaborate agent flow needs a controlled comparison to show its value.

## Initial kit-inspection run

The small scratch run used 12 synthetic training images and 24 disjoint synthetic test images. The default pipeline matched 10 of 24 expected decisions. All three complete kits went to manual review. There were zero false approvals and zero approvals overall. This run measures only the draft with its original quality thresholds. It gives little reason to proceed with a generic kit checker.

## Probe Planner feasibility test

The [UCI hydraulic test-rig dataset](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) provides 2,205 recorded cycles, four fault dimensions and a CC BY 4.0 licence. The first test predicts three levels of internal pump leakage from six sensor channels. The agent can reveal one recorded sensor summary at a time. It ranks candidate channels by expected uncertainty reduction based on the measurements already visible. This setup measures sequential access to recorded observations. It uses no hardware interventions or measured costs in currency or minutes.

Use the same sensor budget for the adaptive policy, a fixed order learned from training data and a random order. Separate test groups by rig configuration. Report macro F1, the actual number of correct predictions and whether later choices vary. If the adaptive policy provides little additional information at a matched budget, reconsider the approach before building a full interface.

Source attribution for the planned dataset use follows Helwig, Pignanelli and Schütze (2015), [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21).

Perplexity's Claude and Gemini models proposed and critiqued the candidates. Official pages, papers, public projects and test outputs were cross-checked during integration.

## 29 December 2026 pilot results

The complete archive transfer did not finish during this session. Five complete sensor members and the label file passed decompression and CRC verification. The results here use those five channels on all 2,205 cycles. The [browser replay](../index.html) and [reproduction instructions](../README.md) are ready for inspection.

At two readings, adaptive achieved 0.725 pooled macro F1 and 1,760 correct predictions. The best fixed subset chosen on training groups achieved 0.771 and 1,837 correct. At three readings, adaptive achieved 0.775 and the marginal fixed order achieved 0.774.

In the [exploratory unavailable-sensor check](pilot-one-channel-unavailable.json), we withheld each of the five channels in turn and let the fixed policy optimize its subset for the same available sensors on training groups. At two readings adaptive still trailed on pooled macro F1, 0.680 versus 0.712. At three readings the values were 0.715 versus 0.710. The five scenarios reuse the same 2,205 cycles. They do not represent 11,025 independent observations.

Decision. Retain the prototype as a tested demonstration of sequential evidence selection. The present results are insufficient for a competition pitch claiming that the adaptive policy obtains better diagnoses with fewer measurements. Make any stronger claim depend on an independently held-out experiment with a defined measurement cost and a credible fixed comparison.
