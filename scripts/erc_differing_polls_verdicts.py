"""Verdicts on the 34 matched polls more than 1 pp apart from the model's source (15 Dec 2026).

Each poll was read on its deposited page. This script keeps the verdicts, recomputes the source's
figures from the figures printed on the page, and writes docs/erc_polls_verdicts_2026-12-15.csv.

    python -m scripts.erc_differing_polls_verdicts
"""
import pandas as pd

MATCHED = "docs/erc_polls_coverage_2026-12-15_matched.csv"
OUT = "docs/erc_polls_verdicts_2026-12-15.csv"
FAMILIES = ["PS", "AD", "CH", "IL", "BE", "CDU", "PAN", "L"]


def rebase(figures, nonanswer):
    """Figures over a base that holds `nonanswer` percent of non-answers, rebased without them."""
    return {k: v * 100 / (100 - nonanswer) for k, v in figures.items()}


def marktest_projection(ps, psd, cds, cdu, be, others=13.6):
    """Marktest's projection: respondents naming a party, with blank and others fixed."""
    k = (100 - others) / (ps + psd + cds + cdu + be)
    return dict(PS=ps * k, AD=(psd + cds) * k, CDU=cdu * k, BE=be * k)


SAME_PRINT = "same print, other base"
LEFT_OUT = "estimate we left out"
SCENARIO = "scenario we left out"
DAY = "day against the tracker's mean"
ERROR = "error in the source"

OTHER_NAME = ("We read the whole estimate, but it names the coalition PSD/CDS-PP and the vote table names it Portugal à "
              "Frente, so it did not join and we fell back to the raw vote.")

# deposit: (verdict, why, page of the source's figures, figures from that page, note)
V = {
    "2011068": ("source", SAME_PRINT, "Resultados.pdf p4", dict(PS=24.0, AD=52.3, CDU=7.5, BE=5.9),
                "The page keeps 3.0 undecided in the base and the source copies it. We take the undecided out."),
    "2014034": ("source", SAME_PRINT, "Barómetro.pdf p4", dict(PS=32.0, AD=32.7, CDU=13.0, BE=6.0),
                "The page keeps 3.6 undecided in the base and the source copies it. We take the undecided out."),
    "2014036": ("source", SAME_PRINT, "Barómetro julho.pdf p4", dict(PS=31.0, AD=35.5, CDU=10.7, BE=6.9),
                "The page keeps 3.9 undecided in the base and the source copies it. We take the undecided out."),
    "2014042": ("source", SAME_PRINT, "Barómetro de Setembro.pdf p4", dict(PS=30.9, AD=37.0, CDU=11.9, BE=5.7),
                "The page keeps 2.6 undecided in the base and the source copies it. We take the undecided out."),
    "2010009": ("source", SAME_PRINT, "Resultados.pdf p14", rebase(dict(PS=28.5, AD=29.7, CDU=4.4, BE=7.1), 16.8),
                "Both rebase p14 T43. The source keeps 'nenhum' (12.6) in the base and we take it out."),
    "2012060": ("ERC", ERROR, "Relatório.pdf p5", dict(PS=32.9, AD=34.8, CDU=11.0, BE=7.6),
                "PSD is printed 26.8 and the source holds 29.8. With 26.8 the page adds up to 100."),
    "2010036": ("neither", ERROR, "Anexo IV Proj. Voto.pdf p1", dict(PS=33.3, AD=44.8, BE=8.5, CDU=6.8),
                "The source repeats Marktest's May 2010 row (deposit 2010026). Ours is the raw vote on p2. "
                "The projection to hold is on p1: PSD 37.3, PS 33.3, BE 8.5, CDS 7.5, CDU 6.8, others 6.6."),
    "2011049": ("ERC", DAY, "Resultados.pdf p4", dict(PS=32.3, AD=47.3, BE=6.3, CDU=7.9),
                "The source holds the page's second column, the tracker's weighted mean, under the day's n of 511. We hold the day."),
    "2011052": ("ERC", DAY, "Resultados.pdf p4", dict(PS=32.1, AD=47.6, BE=6.3, CDU=7.7),
                "The source holds the page's second column, the tracker's weighted mean, under the day's n of 505. We hold the day."),
    "2011058": ("ERC", DAY, "Resultados.pdf p4", dict(PS=31.3, AD=48.8, BE=6.0, CDU=7.9),
                "The source holds the page's second column, the mean of the last four days (2,051 interviews, Ficha Técnica p7), under the day's n of 503. "
                "We hold the day."),
    "2012064": ("source", LEFT_OUT, "Relatório.pdf p148", dict(PS=34.6, AD=40.4, CDU=11.2, BE=8.4),
                "Estimate with abstention treated and undecided shared. Ours is the direct vote, p144."),
    "2013011": ("source", LEFT_OUT, "Relatório.pdf p126", dict(PS=35.1, AD=37.1, CDU=10.7, BE=8.6),
                "Estimate with abstention treated and undecided shared. Ours is the direct vote, p122."),
    "2013018": ("source", LEFT_OUT, "Relatório.pdf p75", dict(PS=36.7, AD=36.3, CDU=11.2, BE=7.9),
                "Estimate with abstention treated and undecided shared. Ours is the direct vote, p71."),
    "2019034": ("source", LEFT_OUT, "Sondagem JN e TSF julho 2019.pdf p39",
                dict(PS=43.2, AD=27.6, CDU=6.8, BE=9.2, PAN=3.6),
                "Fourth column, abstention treated and undecided shared. Ours is the direct vote, p40."),
    "2019045": ("source", LEFT_OUT, "Sondagem JN TSF TVI Setembro 13092019.pdf p40",
                dict(PS=39.2, AD=28.9, CDU=7.7, BE=10.0, PAN=3.2, L=0.9),
                "Fourth column, abstention treated and undecided shared. Ours is the direct vote, p41."),
    "2022043": ("source", SCENARIO, "CNN Abril 29.04.2022 Relatório Completo para depósito.pdf p93",
                dict(PS=41.5, AD=23.6, CH=5.7, IL=10.0, BE=5.1, CDU=4.3, PAN=1.4, L=2.4),
                "Two PSD leaders were tested. The source takes scenario 2 (Montenegro) and we take scenario 1 "
                "(Moreira da Silva), the first asked. The page ranks neither, so this one is a judgement: Montenegro later became leader."),
    "2015023": ("source", LEFT_OUT, "Relatório.pdf p3", dict(AD=38, PS=37, CDU=10, BE=8),
                OTHER_NAME),
    "2015056": ("source", LEFT_OUT, "Relatório Síntese.pdf p3", dict(AD=40, PS=34, CDU=10, BE=7),
                OTHER_NAME),
    "2015058": ("source", LEFT_OUT, "Relatório Síntese.pdf p3", dict(AD=39, PS=33, CDU=11, BE=8),
                OTHER_NAME),
    "2015062": ("source", LEFT_OUT, "Relatório Síntese.pdf p3", dict(AD=39, PS=34, CDU=10, BE=8),
                OTHER_NAME),
    "2015080": ("source", LEFT_OUT, "Relatório Barómetro 2015.pdf p3", dict(AD=41, PS=34, BE=11, CDU=7, PAN=2),
                "We read the estimate only from the Síntese's chart (p4, five parties), and it names the coalition PSD/CDS-PP "
                "where the vote table has Portugal à Frente, so it did not join and we fell back to the raw vote."),
    "2016044": ("source", LEFT_OUT, "Relatório Síntese Sondagem política novembro 2016.pdf p3",
                dict(PS=43, AD=36, BE=8, CDU=6, PAN=2),
                "We read the whole estimate, but its PSD line also carries last year's coalition, 'PSD (PSD/CDS-PP)', and was "
                "left without a party, so it did not join and we fell back to the raw vote."),
    "2026062": ("source", LEFT_OUT, "Relatório Sondagem julho 2026 (versao completa).pdf p33",
                dict(PS=29, AD=29, CH=21, IL=8, L=6, CDU=3, BE=2),
                "We read the whole estimate, but it names the coalition AD and the vote table names it PSD.CDS, so it did not "
                "join and we fell back to the raw vote."),
    "2022025": ("source", LEFT_OUT, "Sondagem ICS ISCTE Janeiro 22 final.pdf p10",
                dict(PS=35, AD=34, CH=6, IL=6, CDU=6, BE=5, PAN=2, L=1),
                "Estimate after imputing the undecided. We read its chart without most of the bars' figures, and a second "
                "chart has only PS and PSD (68 in all)."),
    "2024028": ("source", LEFT_OUT, "RELATORIO TK (27-28-29.02).pdf p10",
                dict(AD=34, PS=27, CH=17, IL=5, BE=5, L=4, CDU=2, PAN=1),
                "Printed with the undecided shared. We read the p10 table right, but a check held it because the page prints "
                "'Outro partido' as -1. What joined was the p11 chart of three parties (78 in all), and rebasing "
                "the whole-number raw vote turns IL 5 into 6.1."),
    "2022004": ("source", SCENARIO, "Relatório Barómetro Vaga 28 Jan 2022.pdf p19",
                rebase(dict(PS=29.0, AD=25.0, CH=5.8, IL=4.6, BE=7.0, CDU=4.9, PAN=3.5, L=0.5), 17.8),
                "All likely voters, leaners included (569). Ours is the decided only (444)."),
    "2023059": ("neither", ERROR, "Relatório Barómetro Dezembro 2023.pdf p21",
                rebase(dict(PS=25.4, AD=24.1, CH=11.6, IL=6.6, BE=8.8, CDU=2.3, PAN=3.0, L=2.9), 13.3),
                "The source takes the right print, scenario 3, which Intercampus calls the best reading (p22), but swaps "
                "two parties: the page gives Livre 2.9 and CDU 2.3 before rebasing, so "
                "Livre 3.3 and CDU 2.7 (the figures without the undecided add up to 86.7), and the source holds 2.7 and 3.3. "
                "Ours is the decided only (397)."),
    "2024002": ("source", SCENARIO, "Relatório Barómetro Janeiro 2024.pdf p20",
                rebase(dict(PS=26.4, AD=20.8, CH=16.6, IL=5.4, BE=7.4, CDU=3.9, PAN=2.2, L=1.3), 14.5),
                "Scenario 3, which Intercampus calls the best reading (p21). Ours is the decided only (444)."),
    "2025046": ("source", SCENARIO, "Relatório Sondagem Pré-eleitoral.pdf p23",
                rebase(dict(AD=27.6, PS=23.1, CH=16.7, IL=5.8, BE=3.2, L=3.0, CDU=2.9, PAN=1.8), 4.2),
                "Scenario 3, which Intercampus calls the best reading (p24). Ours is the decided only (804)."),
    "2013043": ("source", LEFT_OUT, "Intenção de voto.pdf p1", marktest_projection(130, 94, 21, 49, 31), ""),
    "2013073": ("source", LEFT_OUT, "Resultados - Intenção de voto.pdf p1", marktest_projection(124, 100, 19, 39, 31), ""),
    "2013164": ("source", LEFT_OUT, "Anexo IV.pdf p1", marktest_projection(144, 112, 10, 45, 29), ""),
    "2013172": ("source", LEFT_OUT, "Anexo IV.pdf p1", marktest_projection(138, 101, 9, 64, 21), ""),
    "2013176": ("source", LEFT_OUT, "Anexo IV.pdf p1", marktest_projection(143, 103, 6, 69, 26), ""),
}
MARKTEST_2013 = ("Marktest's own projection: it fixes blank and others at 13.6. The projected figures are not on this "
                 "page; they follow from its counts.")


def main():
    x = pd.read_csv(MATCHED, dtype={"deposit": str}).set_index("deposit")
    far = x[x.off_estimate > 1]
    assert set(far.index) == set(V) and len(V) == 34, set(far.index) ^ set(V)
    rows = []
    for deposit, r in far.sort_values(["pollster", "date"]).iterrows():
        verdict, why, page, figures, note = V[deposit]
        gap = {f: figures[f] - r[f + "_source"] for f in figures}
        worst = max(gap, key=lambda f: abs(gap[f]))
        used = {f: r[f + "_estimate"] if r.has_estimate else r[f + "_votes"] for f in FAMILIES}
        both = [f for f in FAMILIES if used[f] > 0 and r[f + "_source"] > 0]
        a, b = sum(used[f] for f in both), sum(r[f + "_source"] for f in both)
        mix = max(abs(100 * used[f] / a - 100 * r[f + "_source"] / b) for f in both)
        rows.append({
            "deposit": deposit, "pollster": r.pollster, "area": r.area, "fieldwork_end": r.date,
            "verdict": verdict, "why": why,
            "off_pp": round(r.off_estimate, 2), "off_between_parties_pp": round(mix, 2),
            "our_print": f"{r.file} p{r.page} {r.table}", "source_print": page,
            "page_minus_source_pp": round(abs(gap[worst]), 2),
            "page_minus_source_party": worst if abs(gap[worst]) > 0.1 else "",
            "note": note or MARKTEST_2013,
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.groupby(["verdict", "why"]).size().to_string())
    print("\nsource figures that the page does not give:")
    print(out[out.page_minus_source_pp > 0.1][["deposit", "page_minus_source_pp", "page_minus_source_party"]].to_string(index=False))
    print("\nbetween the parties, 1 pp or less:", int((out.off_between_parties_pp <= 1).sum()), "of", len(out))


if __name__ == "__main__":
    main()
