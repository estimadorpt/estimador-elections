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
| the source | 28 |
| neither | 2 |

"Gap between parties" compares the two after scaling both to the same total, which is close to what the model sees. It is 1 pp or less in 13 of the 34.

"The source is right" does not mean that ERC is wrong. We publish the vote as it was asked, by rule, and the model's sources hold the pollster's estimate. The gaps on our side are fifteen estimates that the pages print and the published files lack: nine that did not join (CESOP 7, ICS 1, Duplimétrica 1), five from Pitagórica and the projection of 2010036. In seven of the nine we had read the whole estimate. The five other Marktest projections are not printed, so there is nothing there for us to read. The three tracker days are a choice of convention, the day or the mean, and not an error on either side.

### ERC is right (4)

One typing error, and three tracker days for which the source holds the tracker's mean.

| deposit | pollster | area | end | gap, pp | gap between parties, pp | our print | the source's print | what differs |
|---|---|---|---|---|---|---|---|---|
| 2012060 | Aximage | national | 2012-12-07 | 1.5 | 2.0 | Relatório.pdf p5 T15 | Relatório.pdf p5 | PSD is printed 26.8 and the source holds 29.8. With 26.8 the page adds up to 100. |
| 2011049 | Eurosondagem | mainland | 2011-05-26 | 1.5 | 1.3 | Resultados.pdf p4 T15 | Resultados.pdf p4 | The source holds the page's second column, the tracker's weighted mean, under the day's n of 511. We hold the day. |
| 2011052 | Eurosondagem | mainland | 2011-05-29 | 1.2 | 0.9 | Resultados.pdf p4 T16 | Resultados.pdf p4 | The source holds the page's second column, the tracker's weighted mean, under the day's n of 505. We hold the day. |
| 2011058 | Eurosondagem | mainland | 2011-05-31 | 1.2 | 1.2 | Resultados.pdf p4 T16 | Resultados.pdf p4 | The source holds the page's second column, the mean of the last four days (2,051 interviews, Ficha Técnica p7), under the day's n of 503. We hold the day. |

### Neither is right (2)

The source has an error, and our print is not the one to hold either.

| deposit | pollster | area | end | gap, pp | gap between parties, pp | our print | the source's print | what differs |
|---|---|---|---|---|---|---|---|---|
| 2010036 | Marktest | mainland | 2010-07-26 | 9.6 | 7.0 | Anexo IV Proj. Voto.pdf p2 T10 | Anexo IV Proj. Voto.pdf p1 | The source repeats Marktest's May 2010 row (deposit 2010026). Ours is the raw vote on p2. The projection to hold is on p1: PSD 37.3, PS 33.3, BE 8.5, CDS 7.5, CDU 6.8, others 6.6. |
| 2023059 | Intercampus | mainland | 2023-12-21 | 2.7 | 2.6 | Relatório Barómetro Dezembro 2023.pdf p17 T64 | Relatório Barómetro Dezembro 2023.pdf p21 | The source takes the right print, scenario 3, which Intercampus calls the best reading (p22), but swaps two parties: the page gives Livre 2.9 and CDU 2.3 before rebasing, so Livre 3.3 and CDU 2.7 (the figures without the undecided add up to 86.7), and the source holds 2.7 and 3.3. Ours is the decided only (397). |

### The source is right: an estimate we left out (19)

We publish the vote as asked; the source holds the pollster's estimate. In nine of these the estimate did not join its poll, so the loader fell back to the raw vote: in six because the estimate and the vote table name the coalition or the PSD in different ways, in one because a check held the table, and in two because we had read the estimate only in part (2015080 and 2022025). An earlier version of this report said all nine were read in part.

| deposit | pollster | area | end | gap, pp | gap between parties, pp | our print | the source's print | what differs |
|---|---|---|---|---|---|---|---|---|
| 2015023 | CESOP-U.Católica | mainland | 2015-06-16 | 4.0 | 4.1 | Frequências ponderadas.pdf p7 T129 | Relatório.pdf p3 | We read the whole estimate, but it names the coalition PSD/CDS-PP and the vote table names it Portugal à Frente, so it did not join and we fell back to the raw vote. |
| 2015056 | CESOP-U.Católica | mainland | 2015-09-28 | 7.0 | 7.5 | Frequências ponderadas.pdf p5 T33 | Relatório Síntese.pdf p3 | We read the whole estimate, but it names the coalition PSD/CDS-PP and the vote table names it Portugal à Frente, so it did not join and we fell back to the raw vote. |
| 2015058 | CESOP-U.Católica | mainland | 2015-09-28 | 6.9 | 7.0 | Frequências ponderadas.pdf p3 T30 | Relatório Síntese.pdf p3 | We read the whole estimate, but it names the coalition PSD/CDS-PP and the vote table names it Portugal à Frente, so it did not join and we fell back to the raw vote. |
| 2015062 | CESOP-U.Católica | mainland | 2015-09-29 | 5.4 | 5.6 | Frequências ponderadas.pdf p3 T30 | Relatório Síntese.pdf p3 | We read the whole estimate, but it names the coalition PSD/CDS-PP and the vote table names it Portugal à Frente, so it did not join and we fell back to the raw vote. |
| 2015080 | CESOP-U.Católica | mainland | 2015-12-06 | 1.6 | 1.9 | Frequências ponderadas.pdf p18 T118 | Relatório Barómetro 2015.pdf p3 | We read the estimate only from the Síntese's chart (p4, five parties), and it names the coalition PSD/CDS-PP where the vote table has Portugal à Frente, so it did not join and we fell back to the raw vote. |
| 2016044 | CESOP-U.Católica | mainland | 2016-11-22 | 3.7 | 5.0 | Frequências pós ponderação.pdf p10 T93 | Relatório Síntese Sondagem política novembro 2016.pdf p3 | We read the whole estimate, but its PSD line also carries last year's coalition, 'PSD (PSD/CDS-PP)', and was left without a party, so it did not join and we fell back to the raw vote. |
| 2026062 | CESOP-U.Católica | national | 2026-07-10 | 2.4 | 3.0 | frequencias ponderadas.pdf p11 T173 | Relatório Sondagem julho 2026 (versao completa).pdf p33 | We read the whole estimate, but it names the coalition AD and the vote table names it PSD.CDS, so it did not join and we fell back to the raw vote. |
| 2024028 | Duplimétrica/IPESPE | national | 2024-02-29 | 1.1 | 1.1 | RELATORIO TK IPESPE-DUPLIMÉTRICA ELEIÇÕES LEGISLATIVAS PORTUGUESAS CNN-TVI 27-28-29.02.pdf p12 T26 | RELATORIO TK (27-28-29.02).pdf p10 | Printed with the undecided shared. We read the p10 table right, but a check held it because the page prints 'Outro partido' as -1. What joined was the p11 chart of three parties (78 in all), and rebasing the whole-number raw vote turns IL 5 into 6.1. |
| 2022025 | ICS/ISCTE/GFK Metris | mainland | 2022-01-24 | 1.3 | 1.1 | QR Sondagem JAN22.pdf p17 T27 | Sondagem ICS ISCTE Janeiro 22 final.pdf p10 | Estimate after imputing the undecided. We read its chart without most of the bars' figures, and a second chart has only PS and PSD (68 in all). |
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

### The source is right: a scenario we left out (4)



| deposit | pollster | area | end | gap, pp | gap between parties, pp | our print | the source's print | what differs |
|---|---|---|---|---|---|---|---|---|
| 2022004 | Intercampus | mainland | 2022-01-10 | 2.7 | 2.9 | Quadros Resultados Barómetro Vaga 28 Jan 2022.pdf p5 T14 | Relatório Barómetro Vaga 28 Jan 2022.pdf p19 | All likely voters, leaners included (569). Ours is the decided only (444). |
| 2024002 | Intercampus | mainland | 2024-01-20 | 2.1 | 2.1 | Relatório Barómetro Janeiro 2024.pdf p16 T51 | Relatório Barómetro Janeiro 2024.pdf p20 | Scenario 3, which Intercampus calls the best reading (p21). Ours is the decided only (444). |
| 2025046 | Intercampus | mainland | 2025-05-05 | 2.0 | 0.9 | Adicionais Sondagem Pré-eleitoral.pdf p5 T5 | Relatório Sondagem Pré-eleitoral.pdf p23 | Scenario 3, which Intercampus calls the best reading (p24). Ours is the decided only (804). |
| 2022043 | Pitagórica | national | 2022-04-24 | 2.0 | 2.0 | CNN Abril 29.04.2022 Relatório Completo para depósito.pdf p96 T213 | CNN Abril 29.04.2022 Relatório Completo para depósito.pdf p93 | Two PSD leaders were tested. The source takes scenario 2 (Montenegro) and we take scenario 1 (Moreira da Silva), the first asked. The page ranks neither, so this one is a judgement: Montenegro later became leader. |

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

Four errors and, in the last line, a convention. The four are corrected on this branch (data/marktest_polls.csv), not in the live model. The comparison above was run on the uncorrected list.

| row | what it holds | what the page says | page |
|---|---|---|---|
| Aximage, 7 Dec 2012, n 609 | PSD 29.8 | PSD 26.8 | 2012060, Relatório.pdf p5 |
| Marktest, 26 Jul 2010, n 802 | the figures of 20 May 2010 | PSD 37.3, PS 33.3, BE 8.5, CDS 7.5, CDU 6.8, others 6.6 | 2010036, Anexo IV Proj. Voto.pdf p1 |
| Intercampus, 21 Dec 2023, n 611 | Livre 2.7, CDU 3.3 | Livre 3.3, CDU 2.7 (2.9 and 2.3 before rebasing) | 2023059, Relatório p21; Resultados p5 and p6 have 16 and 13 respondents |
| Aximage, 4 Oct 2015, n 603 | fieldwork 30 Sept to 4 Oct 2015 | 31 Oct to 4 Nov 2015 | 2015076, Barómetro Novembro 2015 CM Aximage.pdf p2 and p5 |
| Eurosondagem trackers, 24 May to 2 June 2011 (nine rows) | the mean of the latest days, each under one day's n | both the day and the mean | Resultados.pdf of 2011047, 2011048, 2011049, 2011051, 2011052, 2011054, 2011058, 2011059 and 2011062 |

The fourth one costs the model a poll: 4 Oct 2015 was election day, so the loader takes the row for an exit poll and drops it. With ERC set, the poll comes back with its right date.

In the trackers, each of the nine rows holds the mean of the latest days but carries one day's n. Their weight is therefore about right, but neighbouring rows share interviews, so they are smoothed and lag the day they are dated.

## The two nowcasts

Both are as of 15 Dec 2026, with the same frozen Wikipedia feed, seed (20261123), draws (4 chains of 2,000 after 2,000 tuning steps) and model code. They ran in this clone, into `TEST_` folders, with no export. The run without ERC gives exactly the same draws as that day's live nowcast, so every difference below comes from the ERC polls and from sampling noise. The two folders name different commits (df124d0 and df28354); nothing in `src` differs between them.

**Adding the 32 polls changes very little.** No share moves by more than 0.2 points, which is less than a tenth of its posterior standard deviation. No party's seats move by more than 0.6 on average. The current cycle gains no poll: the latest ERC-only poll ended on 17 Feb 2024. The polls act mainly through the house effects, and through the variances that all cycles share.

P(most seats) moves from PS to CH by 2 to 3 points. The larger move, CH +3.0, is about twice its Monte Carlo error, so part of it may be noise.

### Runs

| run | polls | since May 2025 | max R-hat | min ESS | divergences | gate |
|---|---|---|---|---|---|---|
| without ERC | 652 | 57 | 1.0050 | 1521 | 0 | passes |
| with ERC | 684 | 57 | 1.0047 | 1550 | 0 | passes |

### National shares, mean and 90% interval

| party | without ERC | with ERC | difference | difference before polling error | its Monte Carlo error |
|---|---|---|---|---|---|
| PS | 29.8 (24.1 to 35.9) | 29.7 (24.0 to 35.9) | -0.11 | -0.12 | 0.02 |
| CH | 28.0 (22.2 to 34.3) | 28.2 (22.4 to 34.4) | +0.16 | +0.16 | 0.02 |
| AD | 25.4 (20.3 to 30.8) | 25.2 (20.2 to 30.5) | -0.19 | -0.20 | 0.01 |
| IL | 6.2 (4.6 to 8.2) | 6.3 (4.6 to 8.2) | +0.07 | +0.07 | 0.01 |
| L | 4.0 (2.8 to 5.4) | 4.1 (2.9 to 5.5) | +0.06 | +0.06 | 0.01 |
| CDU | 3.0 (2.2 to 3.8) | 2.9 (2.2 to 3.8) | -0.01 | -0.01 | 0.00 |
| BE | 2.1 (1.5 to 2.9) | 2.2 (1.5 to 2.9) | +0.01 | +0.01 | 0.00 |
| PAN | 1.5 (1.0 to 2.0) | 1.5 (1.1 to 2.1) | +0.03 | +0.03 | 0.00 |

### Seats, mean and 90% HDI

| party | without ERC | with ERC | difference |
|---|---|---|---|
| PS | 75.8 (57 to 90) | 75.4 (58 to 90) | -0.4 |
| CH | 71.0 (54 to 86) | 71.6 (56 to 88) | +0.6 |
| AD | 63.7 (48 to 77) | 63.2 (47 to 76) | -0.5 |
| IL | 9.7 (6 to 13) | 9.9 (5 to 13) | +0.2 |
| L | 5.2 (3 to 7) | 5.3 (3 to 7) | +0.1 |
| CDU | 2.8 (2 to 4) | 2.7 (2 to 4) | -0.0 |
| BE | 1.3 (0 to 2) | 1.3 (0 to 2) | +0.0 |
| PAN | 0.6 (0 to 1) | 0.7 (0 to 1) | +0.0 |

### P(most seats)

| party | without ERC | with ERC | difference, pp | its Monte Carlo error |
|---|---|---|---|---|
| PS | 53.0% | 51.2% | -1.7 | 1.4 |
| CH | 32.7% | 35.7% | +3.0 | 1.5 |
| AD | 11.8% | 10.7% | -1.1 | 1.1 |
| tie for first | 2.5% | 2.4% | -0.2 |  |

### House effects that moved by 0.3 points or more

In points at the latest national shares. 7 of 96; the median move is 0.07 and the largest 0.86. Pollsters only in the second run: Domp.

| pollster | party | without ERC | with ERC | move | posterior sd |
|---|---|---|---|---|---|
| Metris | IL | -1.09 | -0.23 | +0.86 | 0.57 |
| Metris | AD | -0.01 | -0.73 | -0.71 | 0.93 |
| Metris | L | -1.21 | -0.67 | +0.55 | 0.45 |
| Metris | CH | +1.08 | +0.61 | -0.46 | 1.33 |
| Duplimétrica/IPESPE | AD | -0.17 | +0.24 | +0.41 | 0.97 |
| Eurosondagem | IL | -2.10 | -1.75 | +0.35 | 0.30 |
| Multidados | AD | -1.34 | -1.03 | +0.31 | 1.19 |

The moves above are the largest, but those pollsters have no poll since May 2025. What moves today's estimate is smaller and shared: the five pollsters with polls since May 2025 all moved the same way.

| pollster | polls since May 2025 | PS | CH | AD |
|---|---|---|---|---|
| Pitagórica | 18 | +0.14 | -0.17 | +0.20 |
| Aximage | 16 | +0.09 | -0.20 | +0.25 |
| Intercampus | 16 | +0.08 | -0.15 | +0.20 |
| ICS/ISCTE/GFK Metris | 4 | +0.09 | -0.21 | +0.23 |
| CESOP-U.Católica | 3 | +0.19 | -0.25 | +0.20 |
| mean, weighted by polls | 57 | +0.11 | -0.18 | +0.22 |
| the share itself | | -0.12 | +0.16 | -0.20 |

With the ERC polls, the model reads these five as leaning a little more to AD and PS and a little less to CH, and corrects the shares by the same amount the other way. Each move is under one posterior standard deviation of the house effect.

Metris had 2 polls and gains one (2024009, October 2023). Domp enters with one poll.

### Polls used, by cycle

| polls up to | without ERC | with ERC | added |
|---|---|---|---|
| 27 Sept 2009 election | 0 | 10 | 10 |
| 5 June 2011 | 94 | 96 | 2 |
| 4 Oct 2015 | 169 | 175 | 6 |
| 6 Oct 2019 | 110 | 112 | 2 |
| 30 Jan 2022 | 96 | 105 | 9 |
| 10 Mar 2024 | 74 | 77 | 3 |
| 18 May 2025 | 52 | 52 | 0 |
| since 18 May 2025 | 57 | 57 | 0 |
| all | 652 | 684 | 32 |

Ten of the 32 come before the 2009 election, where the model had no poll. They add a whole cycle of polls to compare with a result.

The two polls deposited long after their fieldwork, 2023002 (Domp, April and May 2021) and 2024009 (Metris, October 2023), were checked on their forms: the fieldwork dates are right.
