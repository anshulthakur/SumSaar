"""ISO-3166 country normalization and GPE alias mapping for the World Map explorer."""

# (numeric_id, alpha2, canonical_name, aliases_tuple)
_COUNTRIES = [
    ('004', 'AF', 'Afghanistan', ('afghanistan',)),
    ('008', 'AL', 'Albania', ('albania',)),
    ('012', 'DZ', 'Algeria', ('algeria',)),
    ('024', 'AO', 'Angola', ('angola',)),
    ('032', 'AR', 'Argentina', ('argentina',)),
    ('036', 'AU', 'Australia', ('australia',)),
    ('040', 'AT', 'Austria', ('austria',)),
    ('050', 'BD', 'Bangladesh', ('bangladesh', 'dhaka')),
    ('056', 'BE', 'Belgium', ('belgium', 'brussels')),
    ('064', 'BT', 'Bhutan', ('bhutan',)),
    ('068', 'BO', 'Bolivia', ('bolivia',)),
    ('076', 'BR', 'Brazil', ('brazil', 'brasil')),
    ('100', 'BG', 'Bulgaria', ('bulgaria',)),
    ('104', 'MM', 'Myanmar', ('myanmar', 'burma')),
    ('116', 'KH', 'Cambodia', ('cambodia',)),
    ('124', 'CA', 'Canada', ('canada', 'ottawa')),
    ('144', 'LK', 'Sri Lanka', ('sri lanka', 'colombo')),
    ('152', 'CL', 'Chile', ('chile',)),
    ('156', 'CN', 'China', ('china', "people's republic of china", 'prc', 'beijing')),
    ('170', 'CO', 'Colombia', ('colombia',)),
    ('180', 'CD', 'DR Congo', ('democratic republic of the congo', 'dr congo', 'drc')),
    ('188', 'CR', 'Costa Rica', ('costa rica',)),
    ('191', 'HR', 'Croatia', ('croatia',)),
    ('192', 'CU', 'Cuba', ('cuba', 'havana')),
    ('196', 'CY', 'Cyprus', ('cyprus',)),
    ('203', 'CZ', 'Czechia', ('czechia', 'czech republic')),
    ('208', 'DK', 'Denmark', ('denmark',)),
    ('218', 'EC', 'Ecuador', ('ecuador',)),
    ('818', 'EG', 'Egypt', ('egypt', 'cairo')),
    ('231', 'ET', 'Ethiopia', ('ethiopia',)),
    ('246', 'FI', 'Finland', ('finland',)),
    ('250', 'FR', 'France', ('france', 'paris')),
    ('268', 'GE', 'Georgia', ('georgia',)),
    ('276', 'DE', 'Germany', ('germany', 'berlin', 'bavaria', 'munich')),
    ('288', 'GH', 'Ghana', ('ghana',)),
    ('300', 'GR', 'Greece', ('greece', 'athens')),
    ('348', 'HU', 'Hungary', ('hungary',)),
    ('352', 'IS', 'Iceland', ('iceland',)),
    ('356', 'IN', 'India', ('india', 'bharat', 'new delhi', 'delhi', 'mumbai', 'kerala', 'kochi', 'sabarimala', 'maharashtra', 'bengaluru', 'kolkata', 'chennai')),
    ('360', 'ID', 'Indonesia', ('indonesia', 'jakarta')),
    ('364', 'IR', 'Iran', ('iran', 'tehran')),
    ('368', 'IQ', 'Iraq', ('iraq', 'baghdad')),
    ('372', 'IE', 'Ireland', ('ireland', 'dublin')),
    ('376', 'IL', 'Israel', ('israel', 'jerusalem', 'tel aviv', 'knesset')),
    ('380', 'IT', 'Italy', ('italy', 'rome')),
    ('392', 'JP', 'Japan', ('japan', 'tokyo')),
    ('400', 'JO', 'Jordan', ('jordan', 'amman')),
    ('398', 'KZ', 'Kazakhstan', ('kazakhstan',)),
    ('404', 'KE', 'Kenya', ('kenya', 'nairobi')),
    ('408', 'KP', 'North Korea', ('north korea', 'dprk', 'pyongyang')),
    ('410', 'KR', 'South Korea', ('south korea', 'republic of korea', 'rok', 'seoul')),
    ('414', 'KW', 'Kuwait', ('kuwait',)),
    ('422', 'LB', 'Lebanon', ('lebanon', 'beirut')),
    ('434', 'LY', 'Libya', ('libya',)),
    ('458', 'MY', 'Malaysia', ('malaysia', 'kuala lumpur')),
    ('484', 'MX', 'Mexico', ('mexico', 'mexico city')),
    ('504', 'MA', 'Morocco', ('morocco',)),
    ('524', 'NP', 'Nepal', ('nepal', 'kathmandu')),
    ('528', 'NL', 'Netherlands', ('netherlands', 'the netherlands', 'holland')),
    ('554', 'NZ', 'New Zealand', ('new zealand',)),
    ('566', 'NG', 'Nigeria', ('nigeria', 'abuja')),
    ('578', 'NO', 'Norway', ('norway', 'oslo')),
    ('512', 'OM', 'Oman', ('oman',)),
    ('586', 'PK', 'Pakistan', ('pakistan', 'islamabad')),
    ('275', 'PS', 'Palestine', ('palestine', 'gaza', 'west bank')),
    ('591', 'PA', 'Panama', ('panama',)),
    ('604', 'PE', 'Peru', ('peru',)),
    ('608', 'PH', 'Philippines', ('philippines', 'the philippines', 'manila')),
    ('616', 'PL', 'Poland', ('poland', 'warsaw')),
    ('620', 'PT', 'Portugal', ('portugal',)),
    ('634', 'QA', 'Qatar', ('qatar', 'doha')),
    ('642', 'RO', 'Romania', ('romania',)),
    ('643', 'RU', 'Russia', ('russia', 'russian federation', 'moscow')),
    ('682', 'SA', 'Saudi Arabia', ('saudi arabia', 'riyadh')),
    ('688', 'RS', 'Serbia', ('serbia',)),
    ('702', 'SG', 'Singapore', ('singapore',)),
    ('703', 'SK', 'Slovakia', ('slovakia',)),
    ('706', 'SO', 'Somalia', ('somalia',)),
    ('710', 'ZA', 'South Africa', ('south africa',)),
    ('724', 'ES', 'Spain', ('spain', 'madrid')),
    ('729', 'SD', 'Sudan', ('sudan',)),
    ('752', 'SE', 'Sweden', ('sweden', 'stockholm')),
    ('756', 'CH', 'Switzerland', ('switzerland', 'geneva')),
    ('760', 'SY', 'Syria', ('syria', 'damascus')),
    ('158', 'TW', 'Taiwan', ('taiwan', 'taipei')),
    ('764', 'TH', 'Thailand', ('thailand', 'bangkok')),
    ('792', 'TR', 'Turkey', ('turkey', 'turkiye', 'türkiye', 'ankara')),
    ('804', 'UA', 'Ukraine', ('ukraine', 'kyiv', 'kiev')),
    ('784', 'AE', 'United Arab Emirates', ('united arab emirates', 'uae', 'u.a.e.', 'dubai', 'abu dhabi')),
    ('826', 'GB', 'United Kingdom', ('united kingdom', 'uk', 'u.k.', 'britain', 'great britain', 'england', 'london')),
    ('840', 'US', 'United States', ('united states', 'united states of america', 'us', 'u.s.', 'usa', 'u.s.a.', 'washington', 'new york', 'california', 'texas')),
    ('858', 'UY', 'Uruguay', ('uruguay',)),
    ('860', 'UZ', 'Uzbekistan', ('uzbekistan',)),
    ('862', 'VE', 'Venezuela', ('venezuela', 'caracas')),
    ('704', 'VN', 'Vietnam', ('vietnam', 'viet nam', 'hanoi')),
    ('887', 'YE', 'Yemen', ('yemen',)),
    ('716', 'ZW', 'Zimbabwe', ('zimbabwe',)),
]

BY_ALPHA2 = {alpha2: (num_id, alpha2, name, aliases) for num_id, alpha2, name, aliases in _COUNTRIES}
ALIAS_TO_ALPHA2 = {}
for _num_id, _alpha2, _name, _aliases in _COUNTRIES:
    ALIAS_TO_ALPHA2[_alpha2.lower()] = _alpha2
    ALIAS_TO_ALPHA2[_name.lower()] = _alpha2
    for _alias in _aliases:
        ALIAS_TO_ALPHA2[_alias.lower()] = _alpha2


def normalize_country_code(term: str) -> str | None:
    """Resolve a country name, ISO alpha-2 code, or GPE alias to ISO alpha-2."""
    cleaned = (term or '').strip().lower()
    if not cleaned:
        return None
    return ALIAS_TO_ALPHA2.get(cleaned)


def resolve_country_terms(code_or_name: str) -> tuple[str | None, list[str]]:
    """Return (alpha2, lowercase_terms) for filtering ClusterEntity/headlines."""
    alpha2 = normalize_country_code(code_or_name)
    if not alpha2 or alpha2 not in BY_ALPHA2:
        cleaned = (code_or_name or '').strip()
        return None, [cleaned] if cleaned else []
    _num_id, _a2, name, aliases = BY_ALPHA2[alpha2]
    terms = sorted({name, *aliases})
    return alpha2, terms


def normalize_countries_list(raw_countries: list | None) -> list[str]:
    """Normalize a list of country names/codes into sorted unique ISO alpha-2 codes."""
    codes = set()
    for item in raw_countries or []:
        code = normalize_country_code(str(item or ''))
        if code:
            codes.add(code)
    return sorted(codes)
