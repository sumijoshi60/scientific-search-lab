"""Explicit, individually read AI judgments for the coordinator's three packets.

Only missing abstracts use a mechanical null rule. Grades below are manual
relevance decisions from the supplied masked title/abstract, not word heuristics.
"""
import json
from pathlib import Path
from validate_and_export import validate

HERE = Path(__file__).resolve().parent
DECISIONS = {
    'DRAFT-42': {
        1: (1, 'traffic emissions decreased substantially', 'Lockdown traffic/emissions context is useful, but no accident outcomes are reported.'),
        2: (1, 'decline in vehicular density on roads', 'Describes reduced traffic without accident or injury outcomes.'),
        4: (0, 'reducing the transmission rate', 'Epidemic transmission effects do not address road accidents.'),
        5: (0, 'Fukushima Nuclear Accident', 'Nuclear-risk effects on land markets are unrelated to lockdown road safety.'),
        6: (2, 'rate of road, work, and leisure accidents', 'Road-injury outcomes are compared with2019; statistical nonsignificance does not reduce relevance.'),
        7: (0, 'tensions between national and local governments', 'Lockdown enforcement institutions provide no traffic or injury findings.'),
        9: (0, 'post-lockdown epidemic trajectory', 'Models infection trajectories, not road accidents or mobility outcomes.'),
        11: (2, 'biggest drop was in deaths related to traffic accidents', 'Interrupted time series directly estimates lockdown-related traffic fatalities.'),
        12: (2, 'motor vehicle accidents, pedestrian vehicle accidents', 'Compares trauma mechanisms and road-injury changes against previous years.'),
        13: (1, 'reduction of 43% in all injury-related admissions', 'Overall trauma comparison is useful context, but road-specific changes are not separated.'),
        14: (2, 'significant drop of fatal injuries resulting from road traffic accidents', 'Autopsy comparison directly assesses lockdown traffic fatalities against2019.'),
        16: (1, 'lockdown heavily restricts travel movements', 'Travel restrictions provide mobility context but no road-accident outcomes.'),
        18: (1, 'decreased mobility in retail and recreation', 'Reports lockdown mobility changes without accident or injury outcomes.'),
        20: (2, 'significant drop of fatal injuries resulting from road traffic accidents', 'Autopsy comparison directly assesses lockdown traffic fatalities against2019.'),
        21: (0, 'changes in chemical and biological water quality parameters', 'Groundwater quality is unrelated to traffic accidents.'),
        22: (0, '1993 to 2014', 'Historical trauma characteristics provide no restriction-related accident comparison.'),
        23: (0, 'simulate its transmission between cities and towns', 'Road-mediated influenza transmission does not address accident outcomes or lockdown mobility changes.'),
        24: (0, 'between 2007 and 2010', 'Historical migrant injury differences do not assess lockdown effects.'),
        25: (2, 'traffic accidents were reduced by up to 67%', 'Directly quantifies traffic-accident changes during confinement.'),
        26: (0, 'number of deaths due to Covid', 'Infectious-disease mortality does not address traffic injuries.'),
        27: (0, 'safety standards of imported motor vehicles', 'Traffic-trauma audit and vehicle-safety policy provide no pandemic restriction comparison.'),
        28: (0, 'Sewol ferry accident', 'Ferry rescue accountability is unrelated to lockdown road accidents.'),
        32: (0, 'SEIR models', 'Models epidemic deaths, not traffic injuries.'),
        34: (0, 'Percentage increase in cases', 'COVID case growth during lockdown does not assess road safety.'),
        36: (0, '12-month period during 2017-18', 'Historical motorway incident modeling does not assess lockdown-related changes.'),
        38: (0, 'changes in chemical and biological water quality parameters', 'Groundwater quality is unrelated to traffic accidents.'),
        39: (1, 'reduction of 43% in all injury-related admissions', 'Overall trauma comparison is useful context, but road-specific changes are not separated.'),
        40: (0, 'lockdown strategy', 'General lockdown commentary supplies no traffic or injury outcomes.'),
        43: (0, 'SEIR models', 'Models epidemic deaths, not traffic injuries.'),
        44: (1, 'reduced the amount of traffic on the roads', 'Documents reduced road traffic without accident outcomes.'),
        45: (0, 'essential structure of a road network', 'Road-network graph extraction does not assess lockdown mobility or injuries.'),
        46: (2, 'rate of road, work, and leisure accidents', 'Road-injury outcomes are compared with2019; statistical nonsignificance does not reduce relevance.'),
        47: (0, 'spread of the epidemic', 'Epidemic and hospital-capacity effects do not address road-accident outcomes.'),
    },
    'DRAFT-41': {
        1: (2, 'before lockdown and after lockdown', 'Compares urban pollutant measurements before and during lockdown.'),
        2: (2, 'air quality index (AQI) decreased by 7.80%', 'Quantifies air-quality changes associated with restrictions across44 cities.'),
        3: (2, 'Concentrations of PM2.5, NO2 and SO2 decreased', 'Combines monitoring and modeling to compare lockdown pollution with2019, including ozone increases.'),
        4: (0, 'tensions between national and local governments', 'Lockdown enforcement institutions provide no air-quality or emissions evidence.'),
        5: (2, 'CO and NO(2) have reduced', 'Urban monitoring and satellite comparisons quantify lockdown pollution changes.'),
        6: (2, 'daily O3 mean concentrations increased', 'Directly quantifies urban lockdown pollution changes; increases remain relevant.'),
        7: (2, 'average monthly air quality index', 'Compares Wuhan pollution before lockdown and against earlier years.'),
        8: (2, 'substantial decrease in Nitrogen Dioxide', 'Satellite and monitoring data compare urban lockdown pollution with the prior year.'),
        9: (2, 'spatial pattern of air quality in pre and during-lockdown phases', 'Direct urban pollutant comparisons address lockdown air-quality changes.'),
        11: (2, 'Concentrations of PM2.5, NO2 and SO2 decreased', 'Combines monitoring and modeling to compare lockdown pollution with2019, including ozone increases.'),
        12: (2, 'O(3) concentrations increased by 145%', 'Compares urban pollution before, during and after lockdown; both increases and decreases qualify.'),
        13: (2, 'extreme particulate matter levels simultaneously occurred', 'Observations and models examine persistent or increased pollution despite lockdown emission reductions.'),
        14: (2, 'daily O3 mean concentrations increased', 'Directly quantifies urban lockdown pollution changes; increases remain relevant.'),
        15: (2, 'reductions of NO2 concentrations were 62% and 50%', 'Urban station measurements directly assess pollution during lockdown.'),
        16: (2, 'during the first two weeks of lockdown', 'Global station and satellite comparisons quantify lockdown-associated pollution changes.'),
        17: (2, 'for the year 2019 and 2020', 'Compares city pollution exposure and health impacts under lockdown versus business-as-usual conditions.'),
        18: (2, 'compared between the periods before and during the lockdown', 'Urban pollutant comparisons directly address the question; meteorological confounding limits attribution, not relevance.'),
        19: (2, 'spatial pattern of air quality in pre and during-lockdown phases', 'Direct urban pollutant comparisons address lockdown air-quality changes.'),
        20: (2, 'data during and before the lockdown', 'Compares measured city air pollution before/during lockdown and against2019.'),
        21: (2, 'statistically significant decline', 'Compares pollutant concentrations across cities before/during lockdown and against2019.'),
        23: (2, 'before lockdown and after lockdown', 'Compares urban pollutant measurements before and during lockdown.'),
        24: (2, 'has not improved overall', 'Directly assesses mixed air-quality responses; a negative overall finding remains fully relevant.'),
        25: (0, 'Percentage increase in cases', 'COVID case growth during lockdown does not assess air pollution.'),
        26: (2, 'partial and total lockdown', 'Compares Milan pollutant responses under different lockdown phases.'),
        27: (2, 'air quality index (AQI) decreased by 7.80%', 'Quantifies air-quality changes associated with restrictions across44 cities.'),
        28: (2, 'compared between the periods before and during the lockdown', 'Urban pollutant comparisons directly address the question; meteorological confounding limits attribution, not relevance.'),
        29: (2, 'partial and total lockdown', 'Compares Milan pollutant responses under different lockdown phases.'),
        30: (2, 'measured before-after the start of the quarantine', 'Directly compares PM2.5 across capital cities before and after quarantine.'),
        31: (2, 'quantify air pollution trends pre- and post-lock-down', 'Sensor comparisons directly evaluate both decreased and mixed pollutant responses.'),
        32: (2, 'compared with the same period in the year 2019', 'Urban ground/satellite observations compare lockdown pollution against the prior year.'),
        33: (2, 'reductions of NO2 concentrations were 62% and 50%', 'Urban station measurements directly assess pollution during lockdown.'),
        34: (2, 'measured before-after the start of the quarantine', 'Directly compares PM2.5 across capital cities before and after quarantine.'),
        36: (2, 'Air Quality Index and PM2.5 concentrations were brought down by 25%', 'City air-quality data quantify changes associated with lockdown measures.'),
        37: (2, 'After two weeks of lockdown', 'City monitoring directly measures pollutant changes, including ozone increases.'),
        39: (2, 'average monthly air quality index', 'Compares Wuhan pollution before lockdown and against earlier years.'),
        40: (2, 'comparison of air quality between the lockdown duration and before the lockdown duration', 'City pollutant trend analysis directly compares pre-lockdown and lockdown periods.'),
    },
    'DRAFT-50': {
        1: (0, 'disinfection and hand hygiene', 'Environmental monitoring does not assess staff scheduling or ward coverage.'),
        2: (1, 'All the 47 medical staff on duty', 'Reports staffing and infections around prevention changes, without evaluating rotas or coverage.'),
        3: (0, 'assignment of hospitals/beds', 'Hospital and bed reorganization gives no staffing schedule or workforce-availability evidence.'),
        5: (0, 'cellular therapy operations', 'Cellular-therapy process changes contain no staff-schedule or ward-coverage evidence in the abstract.'),
        6: (1, 'keeping teams and working schedules stable', 'Proposes schedule stability but does not evaluate coverage effectiveness.'),
        7: (0, 'Staff and people management', 'Earlier SARS hospital management lacks schedules, staffing availability or rota-effectiveness evidence.'),
        8: (0, 'Telemedicine Booth', 'Automated patient triage does not assess staffing schedule changes.'),
        9: (1, 'There were 41 medical staff', 'Provides hospital staffing headcounts without schedule or coverage-effectiveness analysis.'),
        11: (1, '12 psychiatric trainees were scheduled', 'Evaluates trainee deployment experiences, without establishing COVID ward coverage effectiveness.'),
        15: (0, 'management of sleep problems', 'Sleep and psychological support alone do not establish staffing-cover effects.'),
        16: (0, 'screening clinic', 'Describes screening and bed preparation without staff rotas or workforce-availability findings.'),
        18: (0, 'adjusting the ventilation system', 'Ventilation engineering increases bed capacity, not staff scheduling coverage.'),
        19: (1, 'symptoms in 23 staff members', 'Ward outbreak staffing-impact context lacks any evaluated schedule change.'),
        20: (0, 'management of sleep problems', 'Sleep and psychological support alone do not establish staffing-cover effects.'),
        21: (1, 'only 3 HCWs', 'Quantifies staff quarantine but does not evaluate schedule changes or coverage.'),
        22: (None, '459 tests were had been conducted, of which only 11 were positive', 'AI reviews disagree whether staff-testing counts supply useful staffing context; no schedule or coverage result is stated.', 'Unresolved partial-versus-irrelevant boundary; left ungraded after source-masked recheck.'),
        23: (0, 'disinfection and hand hygiene', 'Environmental monitoring does not assess staff scheduling or ward coverage.'),
        24: (1, 'keeping teams and working schedules stable', 'Proposes schedule stability but does not evaluate coverage effectiveness.'),
        25: (0, 'regulation for the inpatients, their families and staff', 'General infection-management regulation contains no specific staffing schedule or coverage evidence.'),
        27: (0, 'prior experience with disease epidemics', 'Surgeon preparedness, stress and elective-care changes do not evaluate COVID ward staff schedules.'),
        28: (0, 'newborn calves', 'Veterinary rotavirus vaccination is unrelated to hospital staff rotas.'),
        30: (None, 'health care personnel', 'Very short abstract raises hospital-preparation questions but does not describe staffing methods or findings.', 'Insufficient detail to establish staffing-schedule relevance.'),
        31: (0, 'psychological impact', 'Administrative-staff infection routes and psychological outcomes do not address ward coverage or rotas.'),
        32: (1, 'changes in our university district general hospital trauma and orthopaedic department with regard to staff roles', 'Staff-role changes are described in another service without clear COVID ward-coverage evidence.'),
        33: (0, 'infection control practices and awareness', 'Earlier SARS hygiene practices do not address staffing schedules or coverage.'),
        35: (0, 'infection control and prevention', 'Pediatric infection-prevention guidance has no staff-schedule information.'),
        37: (1, 'There were 41 medical staff', 'Provides hospital staffing headcounts without schedule or coverage-effectiveness analysis.'),
        39: (0, 'reduction in psychiatric admission rates', 'Patient admission changes do not establish staff schedule or coverage effects.'),
        40: (0, 'risk factors for nosocomial outbreaks of SARS', 'Earlier SARS outbreak-risk analysis lacks staffing schedules or coverage changes.'),
        41: (None, '459 tests were had been conducted, of which only 11 were positive', 'Same evidence as P022; no schedule or coverage result resolves the AI relevance disagreement.', 'Unresolved partial-versus-irrelevant boundary; consistent with rechecked duplicate.'),
        42: (0, 'assignment of hospitals/beds', 'Hospital and bed reorganization gives no staffing schedule or workforce-availability evidence.'),
        44: (1, 'on-call dissection rota', 'Earlier surgical-rota outcome evaluation is an indirect analogue, not COVID ward staffing evidence.'),
        45: (0, 'screening clinic', 'Describes screening and bed preparation without staff rotas or workforce-availability findings.'),
        46: (2, 'stress test their rota', 'Models staff availability across infection rates and work patterns to plan COVID staffing coverage.'),
        47: (1, 'be isolated for 14 days', 'Explicit postoperative staff absence informs workforce planning indirectly; no rota-effectiveness assessment.'),
        49: (0, 'effective and useful zoning with PPE', 'Ward zoning and infection prevention do not evaluate staff-schedule changes.'),
        50: (0, 'reduction in psychiatric admission rates', 'Patient admission changes do not establish staff schedule or coverage effects.'),
    },
    'DRAFT-49': {
        1: (1, 'lack of PPE', 'Documents COVID PPE shortages without estimating requirements.'),
        2: (0, 'protective effects of appropriate personal protective equipment', 'Tests infection protection, not equipment consumption or stock requirements.'),
        3: (1, 'outside the traditional supply chain', 'Describes procurement difficulties without a substantive demand-estimation method.'),
        4: (0, 'personal disaster preparedness', 'Staff household readiness does not estimate hospital PPE needs.'),
        5: (1, 'At least one piece of standard PPE was unavailable', 'Quantifies PPE shortages and reuse but not required stock or future consumption.'),
        6: (0, 'relationship between written respiratory programs and reported practices', 'Respirator-program compliance does not address supply estimation.'),
        7: (0, 'exhaustion due to heavy workloads and protective gear', 'Provider experiences contain no equipment-demand or procurement findings.'),
        11: (0, 'adverse reactions', 'PPE discomfort is unrelated to estimating hospital equipment requirements.'),
        12: (0, 'would not remain on duty', 'Hypothetical responder attendance concerns do not estimate PPE consumption or document hospital supply.'),
        13: (0, 'clinical practice of GPs changed', 'Earlier SARS clinical behavior does not address PPE quantities or supply planning.'),
        14: (0, 'would report to work', 'Work attendance and protection confidence do not establish PPE supply requirements.'),
        15: (2, 'combines historical data on the consumption of personal protective equipment', 'COVID hospital demand forecasts explicitly combine consumption, protocols and epidemiology to calculate safety stock.'),
        16: (0, 'D‐dimer levels could predict mortality', 'Clinical mortality prediction does not estimate protective-equipment demand.'),
        17: (1, 'worldwide shortage of respiratory protective equipment', 'Shortage conservation and reuse advice lacks a substantive requirement-estimation method.'),
        18: (0, 'selecting and removing PPE', 'PPE adherence and removal practice do not address supply quantities.'),
        19: (0, 'Gear manufacturing', 'Mechanical gear machining is unrelated to medical protective equipment.'),
        20: (1, 'hospitals are reporting shortages', 'PPE production alternatives address shortages without estimating hospital demand.'),
        21: (0, 'roles of vitamin D', 'Vitamin-D infection research does not address protective-equipment stock.'),
        22: (0, 'calculate the risk of being infected', 'Models infection risk from protective effectiveness, not PPE consumption or stock requirements.'),
        23: (1, 'N95-respirators, Filter masks, and PPE-suits were grossly lacking', 'Hospital inventory shortages are assessed without demand forecasting.'),
        24: (0, 'acceptability of a novel PAPR', 'Respirator fit and acceptability do not estimate equipment requirements.'),
        25: (1, 'global supply chain limitations', 'Describes shortage-response manufacturing capacity without estimating required hospital quantities.'),
        26: (0, 'anxiety levels are high', 'Staff anxiety and testing access do not establish protective-equipment stock needs.'),
        27: (0, 'acceptability of a novel PAPR', 'Respirator fit and acceptability do not estimate equipment requirements.'),
        28: (2, 'anticipated needs for ICU and non-ICU beds, ventilators, and personal protective equipment supplies', 'Hospital planning models explicitly forecast PPE requirements with configurable inputs.'),
        29: (1, '35.1% have no PPE kits', 'Documents PPE availability and self-procurement without a demand-estimation method.'),
        30: (1, 'stockpile or have reserve medical supplies', 'Earlier influenza hospital stockpiling assessment supplies indirect planning context, not COVID demand estimates.'),
        31: (0, 'assess the use efficacy of PPE', 'Use/adherence frequencies do not establish consumption or required stock.'),
        32: (1, 'shortage of personal protective equipment', 'Describes supply shortages and delayed manufacturing output without requirement forecasts.'),
        33: (1, 'optimize the use of protective gear and ration the supplies', 'General rationing and reuse guidance lacks a substantive quantity-estimation method.'),
        34: (1, '56.7% hospitals lacked PPE', 'Hospital PPE shortages are measured without demand estimation.'),
        36: (0, 'information needs among Ethiopian health professionals', 'Health-information access is unrelated to PPE supply planning.'),
        37: (0, 'lockdown strategy', 'Lockdown commentary provides no PPE requirement or procurement evidence.'),
        38: (0, 'equipment needed to set up working from home', 'Home-working technology is outside hospital protective-equipment supply scope.'),
        39: (1, '56.7% hospitals lacked PPE', 'Hospital PPE shortages are measured without demand estimation.'),
        41: (0, 'appropriate use of personal protective equipment', 'Earlier SARS PPE-use beliefs and compliance do not establish equipment-demand estimates.'),
        42: (1, 'shortages of personal protective equipment', 'Helmet repurposing addresses supply shortages without estimating hospital requirements.'),
        43: (0, 'D-dimer levels could predict mortality', 'Clinical mortality prediction does not estimate protective-equipment demand.'),
        44: (0, 'frequency of asthma exacerbation', 'Asthma clinical outcomes do not address PPE requirements.'),
        45: (0, 'exhaustion due to heavy workloads and protective gear', 'Provider experiences contain no equipment-demand or procurement findings.'),
        46: (0, 'selective adherence and non-adherence to universal precautions', 'Behavioral compliance barriers do not establish hospital PPE supply requirements.'),
        47: (0, 'motivation and hesitation', 'Staff willingness to work does not address protective-equipment consumption or stock.'),
        48: (1, '35.1% have no PPE kits', 'Documents PPE availability and self-procurement without a demand-estimation method.'),
        50: (0, 'frequency of asthma exacerbation', 'Asthma clinical outcomes do not address PPE requirements.'),
        51: (0, 'adverse reactions', 'PPE discomfort is unrelated to estimating hospital equipment requirements.'),
        52: (1, 'recommended quantities', 'Earlier SARS stock guidance uses staff, units and duration; useful analogue rather than COVID-specific evidence.'),
    },
    'DRAFT-48': {
        2: (0, 'renewable aviation fuels', 'Aviation-fuel production does not assess hospital waste during COVID.'),
        4: (1, 'limited number of processing facilities', 'Earlier Ebola waste-capacity evidence is useful background, not COVID waste generation.'),
        5: (1, 'practice of medical waste disposal', 'COVID hospital waste practices are described without amounts or capacity estimates.'),
        6: (1, 'classification and selection of corresponding disinfection technologies', 'COVID waste-management guidance is useful but does not quantify extra waste.'),
        7: (0, 'reallocation of health care capacity', 'Hospital service reorganization provides no medical-waste generation evidence.'),
        9: (1, 'Hospital wastes are being disposed of without undergoing any treatment', 'Medical-waste concerns are useful; reported quantities concern city-wide waste, not hospital generation.'),
        10: (0, 'pyrolysis characteristics', 'Laboratory decomposition characteristics do not establish pandemic waste generation or capacity.'),
        12: (None, 'computational experiments and quantitative analyses', 'AI reviews differ on whether this planning-model abstract supplies enough specific capacity-estimate evidence for the frozen guide.', 'Unresolved full-versus-partial boundary; numerical waste/capacity estimates are not given in the abstract.'),
        14: (0, 'characteristics and clinical outcomes', 'Clinical severity and patient demographics do not address waste generation.'),
        15: (1, 'amount of used personal protective equipment', 'Describes increased PPE waste and management measures without quantity estimates.'),
        18: (1, 'guidelines related to solid waste collection', 'COVID household waste-handling guidance is indirect context, not hospital waste quantities.'),
        19: (1, 'wastewater and wastes of medical organizations', 'COVID medical-waste disinfection guidance supplies management context without generation estimates.'),
        20: (0, 'efficiency of diagnosis and treatment', 'Hospital operations and patient counts contain no waste-generation findings.'),
        21: (1, 'medical waste disposal capacity is seriously inadequate', 'Describes a qualitative capacity shortage and treatment guidance without useful numerical estimates.'),
        22: (0, 'risk of Sars-Cov-2 infection', 'Urological procedure infection risk does not address waste.'),
        23: (0, 'heavy metal leaching behaviour', 'Ash chemical properties do not assess COVID-related waste increases or capacity.'),
        24: (1, 'practice of medical waste disposal', 'COVID hospital waste practices are described without amounts or capacity estimates.'),
        25: (0, 'efficiency of diagnosis and treatment', 'Hospital operations and patient counts contain no waste-generation findings.'),
        27: (0, 'reallocation of health care capacity', 'Hospital service reorganization provides no medical-waste generation evidence.'),
        28: (1, 'guidelines related to solid waste collection', 'COVID household waste-handling guidance is indirect context, not hospital waste quantities.'),
        29: (1, 'Revised criteria for infectious waste management', 'Earlier medical-waste regulation gives handling context, not COVID generation estimates.'),
        30: (1, 'technique retrofit of medical wastes centralized incineration facilities', 'General medical-waste treatment upgrades provide indirect management context without COVID generation estimates.'),
        31: (0, 'risk of Sars-Cov-2 infection', 'Urological procedure infection risk does not address waste.'),
        33: (1, 'classification and selection of corresponding disinfection technologies', 'COVID waste-management guidance is useful but does not quantify extra waste.'),
        34: (1, '0.85 kg per patient-day to 2.7 kg per patient-day', 'Quantifies increased waste during an earlier SARS outbreak, not COVID; useful analogue only.'),
        36: (0, 'characteristics and clinical outcomes', 'Clinical severity and patient demographics do not address waste generation.'),
        37: (1, 'amount of used personal protective equipment', 'Describes increased PPE waste and management measures without quantity estimates.'),
        38: (0, 'Protecting healthcare workers', 'Staff infection protection contains no medical-waste generation evidence.'),
        39: (0, '12% increase in household FLW', 'Household food waste is outside hospital medical-waste scope.'),
        40: (0, 'disinfection and wastes disposal protocols', 'Merely lists waste disposal among screening procedures; provides no waste findings or substantive handling guidance.'),
        41: (0, '12% increase in household FLW', 'Household food waste is outside hospital medical-waste scope.'),
        43: (1, 'improve China\'s abilities of medical waste management and disposal', 'General facility-management improvements supply indirect context without pandemic waste-generation estimates.'),
        44: (0, 'effect of asthma on the disease progression', 'Asthma outcomes do not assess hospital waste.'),
        46: (1, 'Data on medical waste generation', 'Earlier hospital waste rates provide baseline context, not a COVID-related increase.'),
        47: (1, 'principles of waste management program', 'General medical-waste handling principles are indirect context without COVID quantity estimates.'),
        48: (1, 'wastewater and wastes of medical organizations', 'COVID medical-waste disinfection guidance supplies management context without generation estimates.'),
    },
}


def save(query_id):
    packet = json.loads((HERE / 'judge_packets' / f'{query_id}.json').read_text())
    manual = DECISIONS[query_id]
    rows = []
    required = set()
    for paper in packet['papers']:
        i = int(paper['packet_id'].rsplit('P', 1)[1])
        if not paper['abstract'].strip():
            grade, quote, reason, uncertainty = (None, ' '.join(paper['title'].split()[:12]),
                                                'No abstract supplied; insufficient evidence under the fixed judging protocol.',
                                                'Missing abstract; left ungraded.')
            # Retain exact whitespace when taking a title excerpt.
            if quote not in paper['title']:
                quote = paper['title'][:80]
        else:
            required.add(i)
            entry = manual[i]
            grade, quote, reason = entry[:3]
            uncertainty = entry[3] if len(entry) > 3 else ''
            for old, new in [('with2019', 'with 2019'), ('against2019', 'against 2019'), ('across44', 'across 44')]:
                reason = reason.replace(old, new)
        rows.append(dict(query_id=query_id, packet_id=paper['packet_id'], grade=grade,
                         status='needs_review' if grade is None else 'graded',
                         evidence_excerpt=quote, rationale=reason, uncertainty=uncertainty))
    assert required == set(manual), ('Manual decision coverage mismatch', required ^ set(manual))
    validate(rows, packet)
    path = HERE / 'judgments' / f'{query_id}.json'
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    print(query_id, len(rows), 'validated')


if __name__ == '__main__':
    import sys
    for q in sys.argv[1:]:
        save(q)
