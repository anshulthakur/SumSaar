export const ALL_TOPICS = [
  'AI & Tech',
  'Economy',
  'Infrastructure',
  'Science',
  'Policy',
  'World',
];

export const THEMATIC_TOPIC_TERMS = {
  'ai & tech': [
    'AI & Tech', 'AI', 'Artificial Intelligence', 'Tech', 'Technology',
    'Software', 'Semiconductor', 'Semiconductors', 'Cybersecurity',
    'OpenAI', 'Google', 'Apple', 'Microsoft', 'Nvidia', 'Robotics',
  ],
  economy: [
    'Economy', 'Economic', 'Finance', 'Financial', 'Markets', 'Inflation',
    'GDP', 'Trade', 'Central Bank', 'Banking', 'Tariff', 'Tariffs', 'Stock',
  ],
  'stock market': [
    'Stock Market', 'Stocks', 'Equities', 'Sensex', 'Nifty', 'NSE', 'BSE',
    'IPO', 'Wall Street', 'Nasdaq', 'S&P', 'Market', 'Shares',
  ],
  infrastructure: [
    'Infrastructure', 'Energy', 'Power', 'Grid', 'Railway', 'Railways',
    'Metro', 'Highway', 'Port', 'Airport', 'Telecom', 'Solar', 'Construction',
  ],
  science: [
    'Science', 'Space', 'NASA', 'ISRO', 'Climate', 'Research',
    'Medicine', 'Biotech', 'Physics', 'Health', 'Astronomy',
  ],
  policy: [
    'Policy', 'Government', 'Parliament', 'Supreme Court', 'Regulation',
    'Law', 'Election', 'Ministry', 'Senate', 'Legislation', 'Governance',
  ],
  world: [
    'World', 'Geopolitics', 'Diplomacy', 'UN', 'Conflict',
    'Treaty', 'Foreign', 'International', 'Global',
  ],
};

export function storyMatchesTopic(story, topic) {
  const qTopic = (topic || '').trim().toLowerCase();
  if (!qTopic) return false;
  const expanded = THEMATIC_TOPIC_TERMS[qTopic];
  const terms = expanded ? expanded.map((t) => t.toLowerCase()) : [qTopic];
  const storyTopics = (story.topics || []).map((t) => String(t).toLowerCase());
  const headline = String(story.headline || '');

  return terms.some((term) => {
    if (storyTopics.some((st) => st === term || st.includes(term))) return true;
    const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    return new RegExp(`\\b${escaped}\\b`, 'i').test(headline);
  });
}
