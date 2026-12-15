# ERC polls in the nowcast: the comparison of 15 Dec 2026

This is a comparison only. The live model, its daily job, its outputs and the site are unchanged.

## The setting, and what this run can show

The ERC polls are read with the pollster's estimate where it is whole, and `share_of_votes` otherwise. National and mainland polls are both used (`DEFAULT_BASIS` and `DEFAULT_AREAS` in `src/data/erc_polls.py`, commit df124d0).

This setting was chosen after seeing how the ERC polls matched the model's sources (`docs/erc_polls_coverage_2026-12-15.md`). The run therefore describes the effect of adding the polls. It does not pass or fail anything.

A matched poll keeps the source's figures, so the two runs differ only by the 32 polls that ERC has and the sources lack. The 34 polls below do not enter the comparison. They matter because they show where ERC could correct the data the model already uses.

## The 34 matched polls more than 1 pp apart

Each was read on its deposited page. "The source" is Marktest's list or the Wikipedia feed. The source's figures were recomputed from the page's: 31 of the 34 rows follow from the page to the decimal, and the other three are errors in the source.

| which is right | polls |
|---|---|
| ERC | 4 |
| the source | 29 |
| neither | 1 |

"Gap between parties" compares the two after scaling both to the same total, which is close to what the model sees. It is 1 pp or less in 13 of the 34.

### ERC is right (4)

One typing error, and three tracker days for which the source holds the tracker's mean.

| deposit | pollster | area | end | gap, pp | gap between parties, pp | our print | the source's print | what differs |
|---|---|---|---|---|---|---|---|---|
| 2012060 | Aximage | national | 2012-12-07 | 1.5 | 2.0 | Relatório.pdf p5 T15 | Relatório.pdf p5 | PSD is printed 26.8 and the source holds 29.8. With 26.8 the page adds up to 100. |
| 2011049 | Eurosondagem | mainland | 2011-05-26 | 1.5 | 1.3 | Resultados.pdf p4 T15 | Resultados.pdf p4 | The source holds the page's second column, the tracker's weighted mean, under the day's n of 511. We hold the day. |
| 2011052 | Eurosondagem | mainland | 2011-05-29 | 1.2 | 0.9 | Resultados.pdf p4 T16 | Resultados.pdf p4 | The source holds the page's second column, the tracker's weighted mean, under the day's n of 505. We hold the day. |
| 2011058 | Eurosondagem | mainland | 2011-05-31 | 1.2 | 1.2 | Resultados.pdf p4 T16 | Resultados.pdf p4 | The source holds the page's second column, the mean of the last four days (2,051 interviews, Ficha Técnica p7), under the day's n of 503. We hold the day. |

### Neither is right (1)

The source repeats another poll, and our print is the raw vote where the page also has a projection.

| deposit | pollster | area | end | gap, pp | gap between parties, pp | our print | the source's print | what differs |
|---|---|---|---|---|---|---|---|---|
| 2010036 | Marktest | mainland | 2010-07-26 | 9.6 | 7.0 | Anexo IV Proj. Voto.pdf p2 T10 | Anexo IV Proj. Voto.pdf p1 | The source repeats Marktest's May 2010 row (deposit 2010026). Ours is the raw vote on p2. The projection to hold is on p1: PSD 37.3, PS 33.3, BE 8.5, CDS 7.5, CDU 6.8, others 6.6. |

### The source is right: an estimate we left out (19)

We publish the vote as asked; the source holds the pollster's estimate. In nine of these we had read the estimate but only in part, so the loader fell back to the raw vote.

| deposit | pollster | area | end | gap, pp | gap between parties, pp | our print | the source's print | what differs |
|---|---|---|---|---|---|---|---|---|
| 2015023 | CESOP-U.Católica | mainland | 2015-06-16 | 4.0 | 4.1 | Frequências ponderadas.pdf p7 T129 | Relatório.pdf p3 | We read the estimate without its PSD/CDS line, so we fell back to the raw vote. |
| 2015056 | CESOP-U.Católica | mainland | 2015-09-28 | 7.0 | 7.5 | Frequências ponderadas.pdf p5 T33 | Relatório Síntese.pdf p3 | We read the estimate without its PSD/CDS line, so we fell back to the raw vote. |
| 2015058 | CESOP-U.Católica | mainland | 2015-09-28 | 6.9 | 7.0 | Frequências ponderadas.pdf p3 T30 | Relatório Síntese.pdf p3 | We read the estimate without its PSD/CDS line, so we fell back to the raw vote. |
| 2015062 | CESOP-U.Católica | mainland | 2015-09-29 | 5.4 | 5.6 | Frequências ponderadas.pdf p3 T30 | Relatório Síntese.pdf p3 | We read the estimate without its PSD/CDS line, so we fell back to the raw vote. |
| 2015080 | CESOP-U.Católica | mainland | 2015-12-06 | 1.6 | 1.9 | Frequências ponderadas.pdf p18 T118 | Relatório Barómetro 2015.pdf p3 | We read the estimate without its PSD/CDS line, so we fell back to the raw vote. |
| 2016044 | CESOP-U.Católica | mainland | 2016-11-22 | 3.7 | 5.0 | Frequências pós ponderação.pdf p10 T93 | Relatório Síntese Sondagem política novembro 2016.pdf p3 | We read the estimate without its PSD line, so we fell back to the raw vote. |
| 2026062 | CESOP-U.Católica | national | 2026-07-10 | 2.4 | 3.0 | frequencias ponderadas.pdf p11 T173 | Relatório Sondagem julho 2026 (versao completa).pdf p33 | We read the estimate without its AD line, so we fell back to the raw vote. |
| 2024028 | Duplimétrica/IPESPE | national | 2024-02-29 | 1.1 | 1.1 | RELATORIO TK IPESPE-DUPLIMÉTRICA ELEIÇÕES LEGISLATIVAS PORTUGUESAS CNN-TVI 27-28-29.02.pdf p12 T26 | RELATORIO TK (27-28-29.02).pdf p10 | Printed with the undecided shared. We read only three parties of it (78 in all), and rebasing the whole-number raw vote turns IL 5 into 6.1. |
| 2022025 | ICS/ISCTE/GFK Metris | mainland | 2022-01-24 | 1.3 | 1.1 | QR Sondagem JAN22.pdf p17 T27 | Sondagem ICS ISCTE Janeiro 22 final.pdf p10 | Estimate after imputing the undecided. We read only its two largest bars (68 in all). |
| 2013043 | Marktest | mainland | 2013-05-30 | 5.5 | 0.1 | Intenção de voto.pdf p1 T19 | Intenção de voto.pdf p1 | Marktest's own projection: it fixes blank and others at 13.6. The projected figures are not on this page; they follow from its counts. |
| 2013073 | Marktest | mainland | 2013-07-18 | 7.3 | 0.1 | Resultados - Intenção de voto.pdf p1 T11 | Resultados - Intenção de voto.pdf p1 | Marktest's own projection: it fixes blank and others at 13.6. The projected figures are not on this page; they follow from its counts. |
| 2013164 | Marktest | mainland | 2013-09-19 | 5.6 | 0.1 | Anexo IV.pdf p1 T9 | Anexo IV.pdf p1 | Marktest's own projection: it fixes blank and others at 13.6. The projected figures are not on this page; they follow from its counts. |
| 2013172 | Marktest | mainland | 2013-10-25 | 3.2 | 0.1 | Anexo IV.pdf p1 T9 | Anexo IV.pdf p1 | Marktest's own projection: it fixes blank and others at 13.6. The projected figures are not on this page; they follow from its counts. |
| 2013176 | Marktest | mainland | 2013-11-21 | 4.3 | 0.2 | Anexo IV.pdf p1 T9 | Anexo IV.pdf p1 | Marktest's own projection: it fixes blank and others at 13.6. The projected figures are not on this page; they follow from its counts. |
| 2012064 | Pitagórica | national | 2012-12-18 | 3.0 | 2.5 | Relatório.pdf p144 T334 | Relatório.pdf p148 | Estimate with abstention treated and undecided shared. Ours is the direct vote, p144. |
| 2013011 | Pitagórica | national | 2013-02-24 | 1.3 | 1.4 | Relatório.pdf p122 T292 | Relatório.pdf p126 | Estimate with abstention treated and undecided shared. Ours is the direct vote, p122. |
| 2013018 | Pitagórica | national | 2013-03-24 | 4.2 | 3.4 | Relatório.pdf p71 T181 | Relatório.pdf p75 | Estimate with abstention treated and undecided shared. Ours is the direct vote, p71. |
| 2019034 | Pitagórica | national | 2019-07-14 | 1.7 | 1.8 | Sondagem JN e TSF julho 2019.pdf p40 T82 | Sondagem JN e TSF julho 2019.pdf p39 | Fourth column, abstention treated and undecided shared. Ours is the direct vote, p40. |
| 2019045 | Pitagórica | national | 2019-09-12 | 1.4 | 0.9 | Sondagem JN TSF TVI Setembro 13092019.pdf p41 T59 | Sondagem JN TSF TVI Setembro 13092019.pdf p40 | Fourth column, abstention treated and undecided shared. Ours is the direct vote, p41. |

### The source is right: a scenario we left out (5)



| deposit | pollster | area | end | gap, pp | gap between parties, pp | our print | the source's print | what differs |
|---|---|---|---|---|---|---|---|---|
| 2022004 | Intercampus | mainland | 2022-01-10 | 2.7 | 2.9 | Quadros Resultados Barómetro Vaga 28 Jan 2022.pdf p5 T14 | Relatório Barómetro Vaga 28 Jan 2022.pdf p19 | All likely voters, leaners included (569). Ours is the decided only (444). |
| 2023059 | Intercampus | mainland | 2023-12-21 | 2.7 | 2.6 | Relatório Barómetro Dezembro 2023.pdf p17 T64 | Relatório Barómetro Dezembro 2023.pdf p21 | Scenario 3, which Intercampus calls the best reading (p22). Ours is the decided only (397). The source swaps two parties: the page gives Livre 2.9 and CDU 2.3 before rebasing, so Livre 3.3 and CDU 2.6, and the source holds 2.7 and 3.3. |
| 2024002 | Intercampus | mainland | 2024-01-20 | 2.1 | 2.1 | Relatório Barómetro Janeiro 2024.pdf p16 T51 | Relatório Barómetro Janeiro 2024.pdf p20 | Scenario 3, which Intercampus calls the best reading (p21). Ours is the decided only (444). |
| 2025046 | Intercampus | mainland | 2025-05-05 | 2.0 | 0.9 | Adicionais Sondagem Pré-eleitoral.pdf p5 T5 | Relatório Sondagem Pré-eleitoral.pdf p23 | Scenario 3, which Intercampus calls the best reading (p24). Ours is the decided only (804). |
| 2022043 | Pitagórica | national | 2022-04-24 | 2.0 | 2.0 | CNN Abril 29.04.2022 Relatório Completo para depósito.pdf p96 T213 | CNN Abril 29.04.2022 Relatório Completo para depósito.pdf p93 | Two PSD leaders were tested. The source takes scenario 2 (Montenegro) and we take scenario 1 (Moreira da Silva), the first asked. The page ranks neither; Montenegro later became leader. |

### The source is right: the same print on another base (5)

Nothing to correct on either side.

| deposit | pollster | area | end | gap, pp | gap between parties, pp | our print | the source's print | what differs |
|---|---|---|---|---|---|---|---|---|
| 2011068 | Aximage | national | 2011-07-08 | 1.6 | 0.0 | Resultados.pdf p4 T16 | Resultados.pdf p4 | The page keeps 3.0 undecided in the base and the source copies it. We take the undecided out. |
| 2014034 | Aximage | national | 2014-06-04 | 1.2 | 0.0 | Barómetro.pdf p4 T3 | Barómetro.pdf p4 | The page keeps 3.6 undecided in the base and the source copies it. We take the undecided out. |
| 2014036 | Aximage | national | 2014-07-07 | 1.4 | 0.0 | Barómetro julho.pdf p4 T3 | Barómetro julho.pdf p4 | The page keeps 3.9 undecided in the base and the source copies it. We take the undecided out. |
| 2014042 | Aximage | national | 2014-09-03 | 1.0 | 0.0 | Barómetro de Setembro.pdf p4 T3 | Barómetro de Setembro.pdf p4 | The page keeps 2.6 undecided in the base and the source copies it. We take the undecided out. |
| 2010009 | Intercampus | mainland | 2010-02-27 | 6.4 | 0.0 | Resultados.pdf p14 T43 | Resultados.pdf p14 | Both rebase p14 T43. The source keeps 'nenhum' (12.6) in the base and we take it out. |

## Errors found in the model's Marktest list

None of these has been changed.

| row | what it holds | what the page says | page |
|---|---|---|---|
| Aximage, 7 Dec 2012, n 609 | PSD 29.8 | PSD 26.8 | 2012060, Relatório.pdf p5 |
| Marktest, 26 Jul 2010, n 802 | the figures of 20 May 2010 | PSD 37.3, PS 33.3, BE 8.5, CDS 7.5, CDU 6.8, others 6.6 | 2010036, Anexo IV Proj. Voto.pdf p1 |
| Intercampus, 21 Dec 2023, n 611 | Livre 2.7, CDU 3.3 | Livre 3.3, CDU 2.6 (2.9 and 2.3 before rebasing) | 2023059, Relatório p21; Resultados p5 and p6 have 16 and 13 respondents |
| Aximage, 4 Oct 2015, n 603 | fieldwork 30 Sept to 4 Oct 2015 | 31 Oct to 4 Nov 2015 | 2015076, Barómetro Novembro 2015 CM Aximage.pdf p2 and p5 |
| Eurosondagem trackers, 24 May to 2 June 2011 (nine rows) | the mean of the latest days, each under one day's n | both the day and the mean | Resultados.pdf p4 of 2011047, 2011049, 2011051, 2011052, 2011058, 2011059 and 2011062 |

The fourth one costs the model a poll: 4 Oct 2015 was election day, so the loader takes the row for an exit poll and drops it. With ERC set, the poll comes back with its right date.

In the trackers, each of the nine rows holds the mean of the latest days but carries one day's n. Their weight is therefore about right, but neighbouring rows share interviews, so they are smoothed and lag the day they are dated.
