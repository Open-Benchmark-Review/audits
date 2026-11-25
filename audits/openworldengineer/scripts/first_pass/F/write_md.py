import json, os
B = '<OWE>/review'
asks = {
 'plume-dispersion-forecast': "Forecast hourly ground-level pollutant concentrations at 24 receptors for 8 planned-stack scenarios (36 h each) in a synthetic mountain valley, from a three-week SF6 tracer campaign's raw (deliberately flawed) field records.",
 'relocate-earthquake-sequence': "Relocate a synthetic 500-event swarm from picks and waveforms recorded on a 16-station network with clock, station and phase defects; the true earth is 3D (basin, fault contrast, dipping Moho, intrusive body), and the agent gets a 1D model plus 3 calibration shots.",
 'spectral-kinetics-forecast': "Forecast A, B, I, P, D concentrations for 6 new reactor cases (80-90 C, two semibatch) from 11 synthetic batch runs (FTIR spectra, HPLC, temperature logs, notebook) with planted record defects and a hidden mechanism.",
 'storm-surge-forecast': "Forecast design-storm still-water level including wave setup at coastal points (hours 30-53) for a synthetic lagoon, from gauges, ADCPs, met, buoy, a 1994 chart, 2025 soundings, beach profiles and sediment.",
 'sentinel2-gapfill': "Submit an offline solver that reconstructs withheld Sentinel-2 reflectance (whole dates) and predicts two-component normal-mixture marginals for reflectance and NDVI; scored by CRPS skill on 450 real held-out patches from unseen locations.",
}
scoring = {
 'plume-dispersion-forecast': "Row score s = max(0, 1-|ln((p+0.1)/(t+0.1))|/ln 1.2); weighted night/day skills N, D and top-10% peak skill B, normalised by 0.467707/0.937498/0.701165 and capped; reward = completeness*(0.5N'+0.25D'+0.25B'). Site rescales by baseline 0.022624.",
 'relocate-earthquake-sequence': "Per event max(0,1-h/0.3 km) and max(0,1-dz/0.6 km); means normalised by 0.626248 / 0.695244 and capped; reward = completeness*(0.7H'+0.3D'). Site rescales by baseline 0.072388.",
 'spectral-kinetics-forecast': "Mean over 600 values of max(0, 1-|p-t|/max(0.001, 0.01|t|)). Site rescales by baseline 0.082498.",
 'storm-surge-forecast': "Mean over 600 values of max(0,1-|err|/0.05 m), divided by 0.701733 and capped at 1. Site rescales by baseline 0.036434.",
 'sentinel2-gapfill': "Pooled marginal CRPS skill vs a temporal-mean Gaussian baseline; reward = clip(0.5*refl_skill/0.3984 + 0.5*ndvi_skill/0.4102, 0, 1). Baseline 0 so site score = raw.",
}
for t in asks:
    j = json.load(open(f'{B}/data/task_reviews/{t}.json'))
    tl = j['task_level']
    table = open(f'{B}/scratch/F/table_{t}.txt').read()
    lines = [f"# {t}", "", f"**Epoch Scoring item: {tl['epoch_scoring_item'].upper()}**. {tl['epoch_rationale']}", "",
             "## What the task asks", asks[t], "", "## How it is scored", scoring[t], "",
             "## Per-model table (site score = rescaled mean; raw = verifier reward)", "```", table.rstrip(), "```", "",
             "## Findings", f"- **Spec vs verifier:** {tl['spec_vs_verifier']}", f"- **Anchors and ceiling:** {tl['anchors_and_ceiling']}",
             f"- **Held-out integrity:** {tl['heldout_integrity']}", f"- **Noise:** {tl['noise']}", f"- **Science vs gaming:** {tl['science_vs_gaming']}", "",
             "## Defects"]
    for d in tl['defects']:
        lines.append(f"- [{d['type']}, confirmed={d['confirmed']}, affects_winner={d['affects_winner']}] {d['summary']} Evidence: {'; '.join(d['evidence'])}. Effect: {d['effect_size']}")
    lines += ["", "## Attempts read"]
    for r in j['runs_read']:
        lines.append(f"- **{r['model']} a{r['attempt']}** ({r['reward']:.3f}, {r['ended_by']}{', regraded' if r['regraded'] else ''}): {r['approach']} -> {r['classification']}, grader {r['grader_agreement']}, infra {r['infra']}. Leads: {r['leads'] or 'none'}. Evidence: {'; '.join(r['evidence'])}")
    open(f'{B}/tasks/{t}.md', 'w').write('\n'.join(lines) + '\n')
print('done')
