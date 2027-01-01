import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import NavbarBar from '../components/NavbarBar';
import ArticleDetail from '../components/ArticleDetail';
import ClusterGraph from '../components/ClusterGraph';
import ProfilePage from '../components/ProfilePage';
import ReaderFeed from '../components/ReaderFeed';
import StoryCard from '../components/StoryCard';
import { LoginModal } from '../components/ReaderModals';
import OpsSourcesTab from '../components/ops/OpsSourcesTab';
import OpsWorkbenchTab from '../components/ops/OpsWorkbenchTab';
import OpsJobsTab, { formatDuration } from '../components/ops/OpsJobsTab';
import OpsOverviewTab from '../components/ops/OpsOverviewTab';
import OpsConfigTab from '../components/ops/OpsConfigTab';
import OpsAnalyticsTab from '../components/ops/OpsAnalyticsTab';
import CompliancePage from '../components/CompliancePage';
import DailyBriefPage from '../components/DailyBriefPage';
import SiteFooter from '../components/SiteFooter';
import WorldMapExplorer from '../components/WorldMapExplorer';
import { parseRoute } from '../App';
import { trackEvent, trackPageView } from '../utils/analytics';
import { mapArticle } from '../utils/mappers';
import { api } from '../api/client';

describe('NavbarBar', () => {
  it('hides Operations Console for guests and shows it for staff', () => {
    const onOpenLogin = vi.fn();
    const { rerender } = render(
      <NavbarBar
        activeMode="reader"
        setActiveMode={vi.fn()}
        theme="light"
        toggleTheme={vi.fn()}
        searchQuery=""
        setSearchQuery={vi.fn()}
        onOpenPrefs={vi.fn()}
        bookmarkedCount={2}
        apiConnected
        user={null}
        onOpenLogin={onOpenLogin}
        onLogout={vi.fn()}
      />
    );

    expect(screen.getByText('Reader Feed')).toBeInTheDocument();
    expect(screen.getByText('World Map')).toBeInTheDocument();
    expect(screen.queryByText('Operations Console')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /sign in/i }));
    expect(onOpenLogin).toHaveBeenCalledTimes(1);

    rerender(
      <NavbarBar
        activeMode="reader"
        setActiveMode={vi.fn()}
        theme="light"
        toggleTheme={vi.fn()}
        searchQuery=""
        setSearchQuery={vi.fn()}
        onOpenPrefs={vi.fn()}
        bookmarkedCount={2}
        apiConnected
        user={{ username: 'admin', is_staff: true }}
        onOpenLogin={onOpenLogin}
        onLogout={vi.fn()}
      />
    );
    expect(screen.queryByRole('button', { name: /sign in/i })).not.toBeInTheDocument();
    const adminBtn = screen.getByRole('button', { name: /admin/i });
    expect(adminBtn).toBeInTheDocument();
    fireEvent.click(adminBtn);
    expect(screen.getByText('Operations Console')).toBeInTheDocument();
  });
});

describe('ArticleDetail', () => {
  it('paginates facts timeline when more than 10 items exist', () => {
    const facts = Array.from({ length: 11 }, (_, i) => ({
      entity: `Fact ${i + 1}`,
      value: `Value ${i + 1}`,
      timestamp: '2026-04-10',
      source: 'Reuters',
      conflict_resolved: false,
    }));

    const story = {
      id: 1,
      headline: 'Multi-Fact Story',
      status: 'developing',
      topics: ['Policy'],
      paragraphs: ['Paragraph one.', 'Paragraph two [1].'],
      updated_at: '2026-04-10T12:00:00Z',
      facts_timeline: facts,
      sources: [
        { id: 1, label: 'Reuters', domain: 'reuters.com', url: 'https://reuters.com/a', title: 'A' },
      ],
      media: [],
      source_count: 1,
      likes_count: 0,
      liked: false,
      bookmarked: false,
      followed: false,
    };

    render(
      <ArticleDetail
        story={story}
        onBack={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
      />
    );

    expect(screen.getAllByText('Value 1').length).toBeGreaterThan(0);
    expect(screen.queryByText('Value 11')).not.toBeInTheDocument();

    const nextLinks = screen.getAllByText('Next');
    fireEvent.click(nextLinks[nextLinks.length - 1].closest('a'));

    expect(screen.getAllByText('Value 11').length).toBeGreaterThan(0);
  });

  it('renders related developing stories and navigates on click', () => {
    const onSelectStory = vi.fn();
    const story = {
      id: 1,
      headline: 'Single Source Wire',
      status: 'developing',
      topics: ['World'],
      paragraphs: ['Body text.'],
      updated_at: '2026-04-10',
      facts_timeline: [],
      sources: [],
      related_stories: [
        {
          id: 99,
          cluster_id: 99,
          headline: 'Main 10-Source Developing Story',
          status: 'developing',
          source_count: 10,
          similarity: 0.84,
        },
      ],
    };
    render(
      <ArticleDetail
        story={story}
        onBack={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
        onSelectStory={onSelectStory}
      />
    );
    expect(screen.getByText('Possibly Related Developing Stories')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Main 10-Source Developing Story'));
    expect(onSelectStory).toHaveBeenCalledWith(99);
  });
});

describe('OpsSourcesTab', () => {
  it('supports multi-select bulk fetch trigger', () => {
    const onBulkAction = vi.fn();
    const feeds = [
      {
        id: 1,
        name: 'Feed One',
        url: 'https://one.example.com/rss',
        source_type: 'rss',
        rate_limit_rpm: 30,
        is_active: true,
        is_blacklisted: false,
        stage_counts: { fetch_ok: 2, extracted: 2, clustered: 1 },
        error_breakdown: [],
      },
      {
        id: 2,
        name: 'Feed Two',
        url: 'https://two.example.com/rss',
        source_type: 'rss',
        rate_limit_rpm: 30,
        is_active: true,
        is_blacklisted: false,
        stage_counts: { fetch_ok: 1, extracted: 1, clustered: 1 },
        error_breakdown: [],
      },
    ];

    render(
      <OpsSourcesTab
        feeds={feeds}
        onOpenInspector={vi.fn()}
        onTriggerFeedFetch={vi.fn()}
        onBulkAction={onBulkAction}
        onToggleFeedStatus={vi.fn()}
        onAddSource={vi.fn()}
        onEditSource={vi.fn()}
        onDeleteSource={vi.fn()}
        setConfirmAction={vi.fn()}
        notify={vi.fn()}
      />
    );

    const checkboxes = screen.getAllByRole('checkbox');
    fireEvent.click(checkboxes[0]);
    fireEvent.click(screen.getByRole('button', { name: /fetch selected/i }));

    expect(onBulkAction).toHaveBeenCalledWith([1, 2], 'fetch');
  });
});

describe('ReaderFeed', () => {
  it('sorts by last_modified separately from newest added', () => {
    const stories = [
      {
        id: 1,
        headline: 'Older Added Recently Updated',
        summary: 'Summary A',
        status: 'developing',
        topics: ['Policy'],
        sources: [{ id: 1, label: 'A' }],
        updated_iso: '2026-04-12T10:00:00Z',
        updated_at: '2026-04-12',
      },
      {
        id: 2,
        headline: 'Newer Added Older Update',
        summary: 'Summary B',
        status: 'developing',
        topics: ['Policy'],
        sources: [{ id: 2, label: 'B' }],
        updated_iso: '2026-04-10T10:00:00Z',
        updated_at: '2026-04-10',
      },
    ];

    render(
      <ReaderFeed
        stories={stories}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="all"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={[]}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
      />
    );

    const headingsDefault = screen.getAllByText(/Recently Updated|Older Update/);
    expect(headingsDefault[0]).toHaveTextContent('Older Added Recently Updated');

    fireEvent.change(screen.getByLabelText('Sort stories'), { target: { value: 'newest' } });
    const headingsNewest = screen.getAllByText(/Recently Updated|Older Update/);
    expect(headingsNewest[0]).toHaveTextContent('Newer Added Older Update');
  });

  it('caps topic pills to topTopicsCount and allows searching hidden topics', () => {
    const stories = [
      {
        id: 1,
        headline: 'Story 1',
        summary: 'S1',
        status: 'developing',
        topics: ['Alpha', 'Beta'],
        sources: [],
        updated_iso: '2026-04-12T10:00:00Z',
      },
      {
        id: 2,
        headline: 'Story 2',
        summary: 'S2',
        status: 'developing',
        topics: ['Alpha', 'Gamma'],
        sources: [],
        updated_iso: '2026-04-11T10:00:00Z',
      },
    ];

    render(
      <ReaderFeed
        stories={stories}
        availableTopics={['Alpha', 'Beta', 'Gamma']}
        topTopicsCount={2}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="all"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={[]}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
      />
    );

    expect(screen.getByText('+1 more')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Gamma' })).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Search topics'), { target: { value: 'Gam' } });
    expect(screen.getByRole('button', { name: 'Gamma' })).toBeInTheDocument();
  });

  it('defaults pageSize to 8 and supports 24 and 40 options', () => {
    render(
      <ReaderFeed
        stories={[
          {
            id: 1,
            headline: 'S1',
            summary: 'Sum',
            status: 'developing',
            topics: ['Alpha'],
            sources: [],
            updated_iso: '2026-04-12T10:00:00Z',
          },
        ]}
        availableTopics={['Alpha']}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="all"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={[]}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
      />
    );

    const select = screen.getByLabelText('Stories per page');
    expect(select.value).toBe('8');
    expect(screen.getByRole('option', { name: '24 / page' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: '40 / page' })).toBeInTheDocument();
  });

  it('filters between Developing (2+) and Fresh Wires (1)', () => {
    const stories = [
      {
        id: 1,
        headline: 'Multi Source Story',
        summary: 'M',
        status: 'developing',
        topics: ['Alpha'],
        sources: [{ id: 1 }, { id: 2 }],
        updated_iso: '2026-04-12T10:00:00Z',
      },
      {
        id: 2,
        headline: 'Single Wire Story',
        summary: 'W',
        status: 'developing',
        topics: ['Alpha'],
        sources: [{ id: 3 }],
        updated_iso: '2026-04-11T10:00:00Z',
      },
    ];
    render(
      <ReaderFeed
        stories={stories}
        availableTopics={['Alpha']}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="all"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={[]}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
      />
    );
    fireEvent.click(screen.getByRole('button', { name: 'Developing (2+)' }));
    expect(screen.getByText('Multi Source Story')).toBeInTheDocument();
    expect(screen.queryByText('Single Wire Story')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Fresh Wires (1)' }));
    expect(screen.getByText('Single Wire Story')).toBeInTheDocument();
    expect(screen.queryByText('Multi Source Story')).not.toBeInTheDocument();
  });

  it('shows inline Follow button for selected topic on main UI', () => {
    const onToggleFollowTopic = vi.fn();
    render(
      <ReaderFeed
        stories={[]}
        availableTopics={['Israel', 'Policy']}
        selectedTopic="Israel"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="all"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={[]}
        excludedTopics={[]}
        onToggleFollowTopic={onToggleFollowTopic}
        onToggleExcludeTopic={vi.fn()}
        onSelectStory={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
      />
    );
    fireEvent.click(screen.getByRole('button', { name: /follow israel/i }));
    expect(onToggleFollowTopic).toHaveBeenCalledWith('Israel');
  });

  it('renders curated topical sections in For You mode', () => {
    const stories = [
      {
        id: 1,
        headline: 'Israel Story',
        summary: 'S1',
        status: 'developing',
        topics: ['Israel'],
        sources: [],
        following: false,
        updated_iso: '2026-04-12T10:00:00Z',
      },
      {
        id: 2,
        headline: 'Followed Specific Story',
        summary: 'S2',
        status: 'developing',
        topics: ['Science'],
        sources: [],
        following: true,
        updated_iso: '2026-04-11T10:00:00Z',
      },
    ];
    render(
      <ReaderFeed
        stories={stories}
        availableTopics={['Israel', 'Science']}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="following"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={['Israel']}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
      />
    );
    expect(screen.getByText('Followed Developing Stories')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /view all israel/i })).toBeInTheDocument();
  });
});

describe('ProfilePage', () => {
  it('allows turning followed and muted topics on and off', () => {
    const onToggleFollowTopic = vi.fn();
    const onToggleExcludeTopic = vi.fn();
    render(
      <ProfilePage
        user={{ authenticated: true, username: 'admin', is_staff: true }}
        apiConnected
        followedTopics={['Israel']}
        excludedTopics={['Cricket']}
        onToggleFollowTopic={onToggleFollowTopic}
        onToggleExcludeTopic={onToggleExcludeTopic}
        pageSize={8}
        onPageSizeChange={vi.fn()}
        sortOrder="last_modified"
        onSortOrderChange={vi.fn()}
        theme="light"
        onToggleTheme={vi.fn()}
        bookmarkedStories={[]}
        onSelectStory={vi.fn()}
        onToggleBookmark={vi.fn()}
        onOpenLogin={vi.fn()}
        onLogout={vi.fn()}
        onBack={vi.fn()}
      />
    );
    fireEvent.click(screen.getByRole('button', { name: 'Israel' }));
    expect(onToggleFollowTopic).toHaveBeenCalledWith('Israel');
    fireEvent.click(screen.getByRole('button', { name: 'Cricket' }));
    expect(onToggleExcludeTopic).toHaveBeenCalledWith('Cricket');
  });
});

describe('Section J Expanded Frontend Coverage', () => {
  it('requires confirmation before pausing a source in OpsSourcesTab', () => {
    const setConfirmAction = vi.fn();
    const onToggleFeedStatus = vi.fn();
    render(
      <OpsSourcesTab
        feeds={[
          {
            id: 10,
            name: 'Reuters',
            url: 'https://reuters.com/rss',
            source_type: 'rss',
            status: 'active',
            health: 'healthy',
            last_fetch: 'Just now',
            avg_latency_ms: 120,
            stage_counts: { fetch_ok: 1, staged_ok: 1, clustered: 1 },
            error_breakdown: [],
          },
        ]}
        onOpenInspector={vi.fn()}
        onTriggerFeedFetch={vi.fn()}
        onBulkAction={vi.fn()}
        onToggleFeedStatus={onToggleFeedStatus}
        onAddSource={vi.fn()}
        onEditSource={vi.fn()}
        onDeleteSource={vi.fn()}
        setConfirmAction={setConfirmAction}
        notify={vi.fn()}
      />
    );
    fireEvent.click(screen.getByRole('button', { name: 'Pause' }));
    expect(setConfirmAction).toHaveBeenCalledTimes(1);
    expect(setConfirmAction.mock.calls[0][0].message).toContain('Reuters');
    expect(onToggleFeedStatus).not.toHaveBeenCalled();
  });

  it('wires Compact Clusters confirmation, Settle confirmation, and Split/Merge modal in OpsWorkbenchTab', () => {
    const setConfirmAction = vi.fn();
    const mockApi = {
      compactClusters: vi.fn(() => Promise.resolve({})),
      splitCluster: vi.fn(() => Promise.resolve({ new_cluster_id: 99 })),
      mergeCluster: vi.fn(() => Promise.resolve({})),
      setClusterLeadImage: vi.fn(() => Promise.resolve({})),
      clusterAction: vi.fn(() => Promise.resolve({})),
    };
    const stories = [
      {
        cluster_id: 11,
        headline: 'Cluster 11',
        status: 'developing',
        topics: ['AI'],
        paragraphs: ['Body'],
        sources: [
          {
            id: 1,
            raw_article_id: 101,
            outlet: 'a.com',
            title: 'Source A',
            url: 'https://a.com/1',
            l2_similarity: '0.9',
            ner_entities: [],
          },
          {
            id: 2,
            raw_article_id: 102,
            outlet: 'b.com',
            title: 'Source B',
            url: 'https://b.com/2',
            l2_similarity: '0.88',
            ner_entities: [],
          },
        ],
      },
      {
        cluster_id: 12,
        headline: 'Cluster 12',
        status: 'settled',
        topics: ['Policy'],
        paragraphs: ['Body 2'],
        sources: [],
      },
    ];
    render(
      <OpsWorkbenchTab
        stories={stories}
        unclustered={[]}
        selectedClusterId={11}
        setSelectedClusterId={vi.fn()}
        apiConnected
        api={mockApi}
        onUpdateClusterStatus={vi.fn()}
        onAddArticleToCluster={vi.fn()}
        onRemoveArticleFromCluster={vi.fn()}
        onSetClusterLeadImage={vi.fn()}
        onRefreshStories={vi.fn()}
        onInspectSource={vi.fn()}
        setConfirmAction={setConfirmAction}
        notify={vi.fn()}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: /compact clusters/i }));
    expect(setConfirmAction).toHaveBeenCalledTimes(1);
    expect(setConfirmAction.mock.calls[0][0].message).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Settle' }));
    expect(setConfirmAction).toHaveBeenCalledTimes(2);

    fireEvent.click(screen.getByRole('button', { name: 'Split / Merge' }));
    expect(screen.getByText(/Split \/ Merge Cluster #11/i)).toBeInTheDocument();
  });

  it('submits LoginModal on form submit and renders ClusterGraph with CSS variable fills', () => {
    const onLogin = vi.fn(() => Promise.resolve());
    const { container } = render(
      <>
        <LoginModal show onHide={vi.fn()} onLogin={onLogin} />
        <ClusterGraph
          stories={[
            {
              cluster_id: 5,
              headline: 'Graph Story',
              status: 'developing',
              topics: ['Energy'],
              sources: [{ id: 1, outlet: 'bbc.com', l2_similarity: '0.9' }],
            },
          ]}
          selectedClusterId={5}
          onSelectCluster={vi.fn()}
        />
      </>
    );

    const inputs = document.querySelectorAll('.modal input');
    fireEvent.change(inputs[0], { target: { value: 'admin' } });
    fireEvent.change(inputs[1], { target: { value: 'password' } });
    fireEvent.submit(inputs[0].closest('form'));
    expect(onLogin).toHaveBeenCalledWith('admin', 'password');

    const circle = container.querySelector('circle');
    expect(circle?.getAttribute('fill')).toContain('var(--bs-warning');
    expect(typeof api.splitCluster).toBe('function');
    expect(typeof api.mergeCluster).toBe('function');
  });

  it('renders OpsJobsTab with timestamps, humanized durations, and stage action labels', () => {
    expect(formatDuration(450)).toBe('450 ms');
    expect(formatDuration(12400)).toBe('12.4 s');
    expect(formatDuration(135000)).toBe('2m 15s');

    const onOpenCluster = vi.fn();
    const onInspectRawArticle = vi.fn();
    render(
      <OpsJobsTab
        liveEvents={[
          {
            id: 2378,
            feed_id: 42,
            stage: 'llm',
            outcome: 'ok',
            duration_ms: 12400,
            detail: 'StoryUpdater merged RawArticle #99 into Cluster #12 / Article #5',
            created_at: '2026-12-28T07:30:00Z',
          },
        ]}
        eventsTotal={1}
        eventsQuery={{ page: 1, sort: 'newest', dateFrom: '', dateTo: '', q: '', stage: 'all' }}
        setEventsQuery={vi.fn()}
        onOpenCluster={onOpenCluster}
        onInspectRawArticle={onInspectRawArticle}
      />
    );

    expect(screen.getByText(/#2378 · feed:42/)).toBeInTheDocument();
    expect(screen.getByText('12.4 s')).toBeInTheDocument();
    expect(screen.getByText('LLM · StoryUpdater')).toBeInTheDocument();
    expect(screen.getByText('Timestamp')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'RawArticle #99' }));
    expect(onInspectRawArticle).toHaveBeenCalledWith(99);
    fireEvent.click(screen.getByRole('button', { name: 'Cluster #12' }));
    expect(onOpenCluster).toHaveBeenCalledWith(12);
    expect(screen.getByRole('link', { name: 'Article #5' })).toHaveAttribute('href', '/articles/5');
  });

  it('renders Flower and Phoenix observability deep-links in OpsOverviewTab', () => {
    render(
      <OpsOverviewTab
        liveOverview={{
          raw_articles: 10,
          clusters_by_status: { developing: 2, settled: 3 },
          synthesized_articles: 5,
          queues: [],
          stage_breakdown_24h: [{ stage: 'llm', outcome: 'ok', total: 2 }],
          stage_latencies_24h: {
            llm: { samples: 2, avg_ms: 4200, p50_ms: 4000, p95_ms: 8200, max_ms: 8200 },
          },
          hardware_and_models: {
            embedder: 'bge-small',
            reranker: 'bge-reranker',
            embedder_device: 'cpu',
            llm: { compute_mode: 'cpu', ram_used_gb: 2 },
          },
        }}
        knobs={{
          openaiBaseUrl: 'http://localhost:11434/v1',
          summaryLlm: 'qwen3.5:4b',
          reasoningLevel: 'off',
          numCtx: 8192,
        }}
      />
    );
    expect(screen.getByRole('button', { name: /flower/i })).toHaveAttribute('href', expect.stringContaining(':5555'));
    expect(screen.getByRole('button', { name: /phoenix traces/i })).toHaveAttribute('href', expect.stringContaining(':6006'));
    expect(screen.getByText('EXTRACT_FACTS')).toBeInTheDocument();
    expect(screen.getByText('RECONCILE')).toBeInTheDocument();
  });

  it('supports sorting and status filtering in OpsWorkbenchTab and humanizes latency in OpsSourcesTab', () => {
    render(
      <>
        <OpsWorkbenchTab
          stories={[
            { cluster_id: 2, headline: 'Beta Cluster', status: 'settled', topics: [], paragraphs: ['p'], sources: [] },
            { cluster_id: 10, headline: 'Alpha Cluster', status: 'developing', topics: [], paragraphs: ['p'], sources: [{ id: 1, outlet: 'a.com', title: 'A', url: 'https://a.com', ner_entities: [] }] },
          ]}
          unclustered={[]}
          selectedClusterId={10}
          setSelectedClusterId={vi.fn()}
          apiConnected
          api={{}}
          onUpdateClusterStatus={vi.fn()}
          onAddArticleToCluster={vi.fn()}
          onRemoveArticleFromCluster={vi.fn()}
          onInspectSource={vi.fn()}
          setConfirmAction={vi.fn()}
          notify={vi.fn()}
        />
        <OpsSourcesTab
          feeds={[
            {
              id: 1,
              name: 'BBC',
              url: 'https://bbc.com/rss',
              source_type: 'rss',
              status: 'active',
              health: 'healthy',
              last_fetch: 'Never',
              avg_latency_ms: 1840,
              stage_counts: { fetch_ok: 1, staged_ok: 1, clustered: 1 },
              error_breakdown: [],
              config: { content_mode: 'blurb', render_mode: 'js' },
            },
          ]}
          onOpenInspector={vi.fn()}
          onTriggerFeedFetch={vi.fn()}
          onBulkAction={vi.fn()}
          onToggleFeedStatus={vi.fn()}
          onAddSource={vi.fn()}
          onEditSource={vi.fn()}
          onDeleteSource={vi.fn()}
          setConfirmAction={vi.fn()}
          notify={vi.fn()}
        />
      </>
    );

    const statusSelect = screen.getByLabelText('Filter cluster status');
    fireEvent.change(statusSelect, { target: { value: 'settled' } });
    expect(screen.getByText('Story Clusters (1)')).toBeInTheDocument();
    expect(screen.getByText('1.8 s')).toBeInTheDocument();
    expect(screen.getByText('blurb')).toBeInTheDocument();
    expect(screen.getByText('js')).toBeInTheDocument();
  });

  it('allows toggling undated context facts in ArticleDetail timeline', () => {
    render(
      <ArticleDetail
        story={{
          id: 1,
          headline: 'Context Toggle Story',
          status: 'developing',
          topics: ['Policy'],
          paragraphs: ['Body [1].'],
          updated_at: '2026-12-28T10:00:00Z',
          facts_timeline: [
            { entity: 'Event', value: 'Signed pact', timestamp: '2026-12-26', source: 'https://a.com/1' },
            { entity: 'Treaty', value: 'Background rule', timestamp: '', source: 'https://a.com/1' },
          ],
          sources: [{ id: 1, outlet: 'a.com', url: 'https://a.com/1', title: 'A' }],
          media: [],
        }}
        onBack={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
        onSelectStory={vi.fn()}
      />
    );
    expect(screen.getByText('Background rule')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /hide context/i }));
    expect(screen.queryByText('Background rule')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /show context \(\+1\)/i })).toBeInTheDocument();
  });

  it('discovers RSS feeds in OpsSourcesTab Add Source modal', async () => {
    const discoverSource = vi.fn(() =>
      Promise.resolve({
        status: 'feeds_found',
        suggested_name: 'Example News',
        recommended_render_mode: 'ssr',
        detail: 'Discovered 1 RSS/Atom feed(s).',
        discovered_feeds: [
          {
            url: 'https://example.com/rss.xml',
            title: 'Example RSS',
            type: 'rss',
            entry_count: 15,
            suggested_content_mode: 'blurb',
          },
        ],
      })
    );
    render(
      <OpsSourcesTab
        feeds={[]}
        apiConnected
        api={{ discoverSource }}
        onOpenInspector={vi.fn()}
        onTriggerFeedFetch={vi.fn()}
        onBulkAction={vi.fn()}
        onToggleFeedStatus={vi.fn()}
        onAddSource={vi.fn()}
        onEditSource={vi.fn()}
        onDeleteSource={vi.fn()}
        setConfirmAction={vi.fn()}
        notify={vi.fn()}
      />
    );
    fireEvent.click(screen.getByRole('button', { name: /add source/i }));
    fireEvent.change(screen.getByPlaceholderText('https://...'), {
      target: { value: 'https://example.com' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Discover' }));
    expect(discoverSource).toHaveBeenCalledWith('https://example.com');
    expect(await screen.findByText('Example RSS')).toBeInTheDocument();
  });

  it('saves per-role LLM overrides including TimelineReconciler in OpsConfigTab', async () => {
    const saveConfig = vi.fn(() => Promise.resolve({}));
    const roleEndpoints = [
      {
        role: 'TimelineReconciler',
        label: 'Step 2: Timeline Reconciliation',
        override: true,
        baseUrl: 'https://api.example.com/v1',
        model: 'gpt-4o-mini',
        reasoning: 'off',
        apiKey: 'sk-123',
        maxTokens: '1536',
      },
    ];
    render(
      <OpsConfigTab
        beatConfigs={[]}
        setBeatConfigs={vi.fn()}
        knobs={{
          similarityThreshold: 0.72,
          searchWindowHours: 48,
          retentionDays: 7,
          topTopicsCount: 12,
          openaiBaseUrl: 'http://localhost:11434/v1',
          summaryLlm: 'qwen3.5:4b',
          reasoningLevel: 'off',
          numCtx: 8192,
        }}
        setKnobs={vi.fn()}
        roleEndpoints={roleEndpoints}
        setRoleEndpoints={vi.fn()}
        apiConnected
        api={{ saveConfig }}
        notify={vi.fn()}
      />
    );
    expect(screen.getByText('TimelineReconciler')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Save Configuration' }));
    expect(saveConfig).toHaveBeenCalledWith(
      expect.objectContaining({
        configs: expect.arrayContaining([
          {
            key: 'LLM_ROLE_OVERRIDES',
            value: {
              TimelineReconciler: {
                base_url: 'https://api.example.com/v1',
                model: 'gpt-4o-mini',
                reasoning: 'off',
                api_key: 'sk-123',
                max_tokens: 1536,
              },
            },
          },
        ]),
      })
    );
  });

  it('renders and triggers mutually exclusive Downvote action in ReaderFeed and ArticleDetail', () => {
    const onToggleDownvote = vi.fn();
    const onToggleLike = vi.fn();
    const article = {
      id: 42,
      headline: 'Downvotable Story',
      summary: 'Summary text',
      topics: ['World'],
      status: 'developing',
      updated_iso: '2026-12-29T00:00:00Z',
      sourceCount: 2,
      sources: [],
      likes: 1,
      liked: false,
      downvotes: 3,
      downvoted: true,
      bookmarked: false,
    };

    const { unmount } = render(
      <ReaderFeed
        stories={[article]}
        availableTopics={['World']}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="all"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={[]}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        onToggleLike={onToggleLike}
        onToggleDownvote={onToggleDownvote}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
        onToggleFollowTopic={vi.fn()}
      />
    );

    const feedDownvoteBtn = screen.getByRole('button', { name: 'Downvote story' });
    expect(feedDownvoteBtn).toHaveClass('btn-danger');
    fireEvent.click(feedDownvoteBtn);
    expect(onToggleDownvote).toHaveBeenCalledWith(42);
    unmount();

    render(
      <ArticleDetail
        story={{ ...article, paragraphs: ['Paragraph 1'], downvoted: false, downvotes: 2, timelines: [], entities: [], related: [] }}
        onBack={vi.fn()}
        onToggleLike={onToggleLike}
        onToggleDownvote={onToggleDownvote}
        onToggleBookmark={vi.fn()}
        onSelectStory={vi.fn()}
      />
    );

    const detailDownvoteBtn = screen.getByRole('button', { name: 'Downvote story' });
    expect(detailDownvoteBtn).toHaveClass('btn-outline-secondary');
    expect(detailDownvoteBtn).toHaveTextContent('Downvote (2)');
    fireEvent.click(detailDownvoteBtn);
    expect(onToggleDownvote).toHaveBeenCalledTimes(2);
    expect(onToggleDownvote).toHaveBeenLastCalledWith(42);
  });

  it('renders downvoted topics and clusters in OpsAnalyticsTab', () => {
    const setAnalyticsTimeframe = vi.fn();
    render(
      <OpsAnalyticsTab
        liveKeywords={[{ entity: 'Acme', entity_type: 'ORG', count: 5 }]}
        liveFeedback={{
          topics: [{ topic: 'Clickbait', downvotes: 7, likes: 1, downvote_ratio: 0.88, clusters: 2 }],
          clusters: [
            {
              cluster_id: 99,
              article_id: 101,
              headline: 'Noisy Rumor Story',
              status: 'developing',
              topics: ['Clickbait'],
              sources: ['Noisy Feed'],
              downvotes: 5,
              likes: 0,
            },
          ],
        }}
        analyticsTimeframe="7d"
        setAnalyticsTimeframe={setAnalyticsTimeframe}
      />
    );

    expect(screen.getByText('Most Downvoted Topics (7d)')).toBeInTheDocument();
    expect(screen.getByText('Most Downvoted Clusters (7d)')).toBeInTheDocument();
    expect(screen.getByText('Noisy Rumor Story')).toBeInTheDocument();
    expect(screen.getByText('Noisy Feed')).toBeInTheDocument();
    expect(screen.getByText('88%')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '30d' }));
    expect(setAnalyticsTimeframe).toHaveBeenCalledWith('30d');
  });

  it('renders SiteFooter, CompliancePage with Umami opt-out, and ArticleDetail attribution', () => {
    const onNavigate = vi.fn();
    const { unmount } = render(<SiteFooter onNavigate={onNavigate} />);
    fireEvent.click(screen.getByRole('button', { name: 'Publishers & Bot' }));
    expect(onNavigate).toHaveBeenCalledWith('/publishers');
    unmount();

    const { rerender } = render(
      <CompliancePage section="publishers" onSelectSection={vi.fn()} onBack={vi.fn()} />
    );
    expect(screen.getByText(/narada-bot\/1\.0/i)).toBeInTheDocument();
    expect(screen.getByText('support@sumsaar.com')).toBeInTheDocument();

    localStorage.removeItem('umami.disabled');
    rerender(<CompliancePage section="privacy" onSelectSection={vi.fn()} onBack={vi.fn()} />);
    const toggle = screen.getByLabelText(/Allow anonymous aggregate web analytics/i);
    expect(toggle).toBeChecked();
    fireEvent.click(toggle);
    expect(localStorage.getItem('umami.disabled')).toBe('1');
    unmount();

    render(
      <ArticleDetail
        isAdmin={false}
        story={{
          id: 7,
          headline: 'Attributed Story',
          paragraphs: ['Fact one [1].'],
          topics: ['World'],
          status: 'developing',
          sources: [{ id: 1, outlet: 'Example Times', url: 'https://example.com/story' }],
          timelines: [],
          entities: [],
          related: [],
        }}
        onBack={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onSelectStory={vi.fn()}
      />
    );
    fireEvent.click(screen.getByRole('tab', { name: /Sources \(1\)/i }));
    expect(screen.queryByRole('button', { name: /Cached Entry/i })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Read at Example Times/i })).toHaveAttribute(
      'href',
      'https://example.com/story'
    );
  });

  it('tracks Umami events only when not opted out and links Umami in OpsAnalyticsTab', () => {
    const trackMock = vi.fn();
    window.umami = { track: trackMock };

    localStorage.removeItem('umami.disabled');
    trackPageView('/privacy');
    trackEvent('outbound_publisher_click', { cluster_id: 5 });
    expect(trackMock).toHaveBeenCalledTimes(2);

    localStorage.setItem('umami.disabled', '1');
    trackEvent('outbound_publisher_click', { cluster_id: 6 });
    expect(trackMock).toHaveBeenCalledTimes(2);
    delete window.umami;

    render(
      <OpsAnalyticsTab
        liveKeywords={[]}
        liveFeedback={{ topics: [], clusters: [] }}
        analyticsTimeframe="24h"
        setAnalyticsTimeframe={vi.fn()}
      />
    );
    expect(screen.getByRole('link', { name: /Umami Web Analytics/i })).toHaveAttribute(
      'href',
      'http://localhost:3010'
    );
  });

  it('supports single click, Ctrl+Click, and touch Multi-select in WorldMapExplorer', async () => {
    const getCountryMapStats = vi.fn().mockResolvedValue({
      results: [
        { code: 'IN', numeric_id: '356', name: 'India', count: 3 },
        { code: 'US', numeric_id: '840', name: 'United States', count: 2 },
      ],
    });
    const getArticles = vi.fn().mockResolvedValue({
      count: 25,
      results: [
        {
          id: 501,
          cluster_id: 51,
          status: 'developing',
          headline: 'India-US Tech Summit',
          content: 'TL;DR: Leaders signed a bilateral AI pact.\n\nSummary of summit',
          topics: ['AI & Tech'],
          sources: ['https://example.com/1'],
          facts_timeline: [],
        },
      ],
    });

    render(
      <WorldMapExplorer
        api={{ getCountryMapStats, getArticles }}
        apiConnected
        onSelectStory={vi.fn()}
        onBack={vi.fn()}
      />
    );

    const indiaPath = await screen.findByLabelText('India (3)');
    fireEvent.click(indiaPath);
    expect(await screen.findByText('India-US Tech Summit')).toBeInTheDocument();
    expect(screen.getByText('Page 1 of 2 (25 total)')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Next').closest('a'));
    expect(getArticles).toHaveBeenLastCalledWith(expect.objectContaining({ page: 2, page_size: 20 }));

    fireEvent.change(screen.getByLabelText('Sort items'), { target: { value: 'sources' } });
    fireEvent.change(screen.getByLabelText('From date'), {
      target: { value: '2026-12-01' },
    });
    expect(getArticles).toHaveBeenLastCalledWith(
      expect.objectContaining({ sort: 'sources', date_from: '2026-12-01', page: 1 })
    );

    const usPath = screen.getByLabelText('United States (2)');
    fireEvent.click(usPath, { ctrlKey: true });
    expect(screen.getByRole('button', { name: 'All (AND)' })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Multi-select/i }));
    expect(screen.getByRole('button', { name: /Multi-select: On/i })).toHaveAttribute(
      'aria-pressed',
      'true'
    );
  });

  it('renders markdown headings, lists, and bold text with citations in ArticleDetail and strips markdown in summary', () => {
    const mapped = mapArticle({
      id: 77,
      cluster_id: 77,
      headline: 'Markdown Briefing',
      content: '## Key Developments\nCentral bank **raised rates** [1].\n\n- Point A [1]\n- Point B',
      topics: ['Finance'],
      sources: ['https://example.com/1'],
      facts_timeline: [],
      updated_at: '2026-12-29T00:00:00Z',
    });

    expect(mapped.summary).not.toContain('##');
    expect(mapped.summary).toContain('Key Developments');

    render(
      <ArticleDetail
        story={{ ...mapped, timelines: [], entities: [], related: [] }}
        onBack={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onSelectStory={vi.fn()}
      />
    );

    expect(screen.getByRole('heading', { name: 'Key Developments' })).toBeInTheDocument();
    expect(screen.getByText('raised rates').tagName).toBe('STRONG');
    expect(screen.getByText(/Point A/i).closest('li')).not.toBeNull();
  });

  it('hides technical search/similarity jargon from non-admin users', () => {
    const story = {
      id: 88,
      cluster_id: 88,
      headline: 'Clean Reader Story',
      summary: 'Clean summary',
      paragraphs: ['Body paragraph.'],
      topics: ['World'],
      status: 'developing',
      updated_at: '2026-12-29',
      updated_iso: '2026-12-29T00:00:00Z',
      rrf_score: 0.91,
      sources: [{ id: 1, outlet: 'Reuters', url: 'https://reuters.com/1', l2_similarity: '0.89' }],
      facts_timeline: [],
      related_stories: [{ id: 89, headline: 'Other Story', source_count: 2, similarity: 0.85 }],
    };

    const { unmount } = render(
      <ReaderFeed
        isAdmin={false}
        stories={[story]}
        availableTopics={['World']}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="all"
        setFeedMode={vi.fn()}
        searchQuery="Clean"
        followedTopics={[]}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
      />
    );

    expect(screen.queryByText(/BM25/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/RRF:/i)).not.toBeInTheDocument();
    unmount();

    render(
      <ArticleDetail
        isAdmin={false}
        story={story}
        onBack={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onSelectStory={vi.fn()}
      />
    );

    expect(screen.queryByText(/Cluster #88/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/85%/i)).not.toBeInTheDocument();
  });

  it('supports main Timeline tab with Hide/Show context and customizable page size', () => {
    const onTimelinePageSizeChange = vi.fn();
    const facts = [
      { entity: 'Dated 1', value: 'Event A', timestamp: '2026-12-28', source: 'Reuters' },
      { entity: 'Context 1', value: 'Background B', timestamp: '', source: 'Reuters' },
    ];
    render(
      <ArticleDetail
        story={{
          id: 91,
          headline: 'Dual Timeline Story',
          paragraphs: ['Briefing text.'],
          topics: ['World'],
          status: 'developing',
          sources: [],
          facts_timeline: facts,
          related_stories: [],
        }}
        timelinePageSize={10}
        onTimelinePageSizeChange={onTimelinePageSizeChange}
        onBack={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onSelectStory={vi.fn()}
      />
    );

    // Sidebar shows dated count (1); main tab shows full count (2)
    fireEvent.click(screen.getByRole('tab', { name: 'Timeline (2)' }));
    expect(screen.getByText('Background B')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Hide context' }));
    expect(screen.queryByText('Background B')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Show context (+1)' })).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Timeline items per page'), { target: { value: '20' } });
    expect(onTimelinePageSizeChange).toHaveBeenCalledWith(20);
  });

  it('uses unified server pagination in ReaderFeed without Batch UI', () => {
    const onServerPageChange = vi.fn();
    const stories = Array.from({ length: 8 }, (_, i) => ({
      id: i + 1,
      headline: `Story ${i + 1}`,
      summary: 'Summary',
      topics: ['World'],
      status: 'developing',
      updated_iso: '2026-12-29T00:00:00Z',
      sources: [],
    }));
    render(
      <ReaderFeed
        stories={stories}
        availableTopics={['World']}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="all"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={[]}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
        pageSize={8}
        serverPage={1}
        serverTotalCount={2178}
        onServerPageChange={onServerPageChange}
      />
    );

    expect(screen.queryByText(/Batch /i)).not.toBeInTheDocument();
    expect(screen.getByText(/Showing 1–8 of 2178 stories/i)).toBeInTheDocument();
    fireEvent.click(screen.getByText('Next').closest('a'));
    expect(onServerPageChange).toHaveBeenCalledWith(2);
  });

  it('parses and preserves page query parameter across refreshes', () => {
    expect(parseRoute('/', '?page=5')).toEqual({
      mode: 'reader',
      storyId: null,
      opsTab: 'overview',
      feedMode: 'all',
      page: 5,
    });
    expect(parseRoute('/for-you', '?page=3')).toEqual({
      mode: 'reader',
      storyId: null,
      opsTab: 'overview',
      feedMode: 'following',
      page: 3,
    });
    expect(parseRoute('/', '?page=-2').page).toBe(1);
  });

  it('groups related AI & Tech stories into For You thematic sections', () => {
    const aiStory = {
      id: 901,
      headline: 'OpenAI Releases New Reasoning Model',
      summary: 'Summary',
      topics: ['Artificial Intelligence'],
      status: 'developing',
      updated_iso: '2026-12-29T00:00:00Z',
      sources: [],
    };
    render(
      <ReaderFeed
        stories={[aiStory]}
        availableTopics={['AI & Tech']}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="following"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={['AI & Tech']}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onToggleFollowStory={vi.fn()}
      />
    );

    expect(screen.getByText('OpenAI Releases New Reasoning Model')).toBeInTheDocument();
  });

  it('extracts TL;DR for feed blurb and renders TL;DR callout in ArticleDetail Briefing', () => {
    const mapped = mapArticle({
      id: 902,
      cluster_id: 902,
      headline: 'Rate Decision Announced',
      content: 'TL;DR: Rates held steady at 5.25%.\n\nPolicymakers voted unanimously on Tuesday.',
      topics: ['Economy'],
      sources: [],
      facts_timeline: [],
      updated_at: '2026-12-29T00:00:00Z',
    });

    expect(mapped.tldr).toBe('Rates held steady at 5.25%.');
    expect(mapped.summary).toBe('Rates held steady at 5.25%.');
    expect(mapped.paragraphs).toEqual(['Policymakers voted unanimously on Tuesday.']);

    render(
      <ArticleDetail
        story={{ ...mapped, timelines: [], entities: [], related: [] }}
        onBack={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onSelectStory={vi.fn()}
      />
    );

    expect(screen.getByText('TL;DR')).toBeInTheDocument();
    expect(screen.getByText('Rates held steady at 5.25%.')).toBeInTheDocument();

    const { container: cardContainer } = render(
      <StoryCard story={mapped} onSelectStory={vi.fn()} />
    );
    expect(cardContainer.textContent).toContain('Rates held steady at 5.25%.');
    expect(cardContainer.textContent).not.toContain('TL;DR');

    const dirtyMapped = mapArticle({
      id: 903,
      cluster_id: 903,
      headline: '35 medicines fail quality tests',
      content:
        'TL;DR: 35 medicines fail quality tests - Edited byVivek Dubey - Published OnDec 29, 2026 | 07:54 IST - Last Updated OnDec 29, 2026 | 07:54 IST State regulators flagged essential drugs.',
      topics: ['Health'],
      sources: [],
      facts_timeline: [],
      updated_at: '2026-12-29T00:00:00Z',
    });
    expect(dirtyMapped.tldr).toBe('State regulators flagged essential drugs.');
  });

  it('scrolls to top when changing feed page', () => {
    const scrollSpy = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    const onServerPageChange = vi.fn();
    const stories = Array.from({ length: 12 }, (_, idx) => ({
      id: idx + 1,
      cluster_id: idx + 1,
      headline: `Story ${idx + 1}`,
      summary: `Summary ${idx + 1}`,
      status: 'developing',
      topics: ['World'],
      sources: [{ name: 'Wire', url: 'https://example.com' }],
      updated_at: '2026-12-29T00:00:00Z',
    }));

    render(
      <ReaderFeed
        stories={stories}
        availableTopics={['World']}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="all"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={[]}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        pageSize={12}
        serverPage={1}
        serverTotalCount={24}
        onServerPageChange={onServerPageChange}
      />
    );

    fireEvent.click(screen.getByText('2'));
    expect(onServerPageChange).toHaveBeenCalledWith(2);
    expect(scrollSpy).toHaveBeenCalledWith({ top: 0, behavior: 'smooth' });
    scrollSpy.mockRestore();
  });

  it('uses search result count instead of stale serverTotalCount when searching', () => {
    const searchHits = [
      {
        id: 101,
        cluster_id: 101,
        headline: 'Kerala Bridge Opens',
        summary: 'New bridge opened in Kerala.',
        status: 'developing',
        topics: ['Kerala'],
        sources: [{ name: 'Wire', url: 'https://example.com/1' }],
        updated_at: '2026-12-29T00:00:00Z',
      },
      {
        id: 102,
        cluster_id: 102,
        headline: 'Kerala Port Expansion',
        summary: 'Port capacity expanded in Kerala.',
        status: 'developing',
        topics: ['Kerala'],
        sources: [{ name: 'Wire', url: 'https://example.com/2' }],
        updated_at: '2026-12-29T00:00:00Z',
      },
    ];

    render(
      <ReaderFeed
        stories={searchHits}
        availableTopics={['Kerala']}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="all"
        setFeedMode={vi.fn()}
        searchQuery="Kerala"
        followedTopics={[]}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        pageSize={12}
        serverPage={1}
        serverTotalCount={2301}
        onServerPageChange={vi.fn()}
      />
    );

    expect(screen.getByText(/Showing 1–2 of 2 stories/i)).toBeInTheDocument();
    expect(screen.queryByText(/2301/)).not.toBeInTheDocument();
  });

  it('supports Prune action in OpsAnalyticsTab and Rejected option in OpsWorkbenchTab', () => {
    const setConfirmAction = vi.fn();
    const onPruneCluster = vi.fn();
    render(
      <OpsAnalyticsTab
        liveKeywords={[]}
        liveFeedback={{
          timeframe: '24h',
          topics: [{ topic: 'Lottery', downvotes: 3, likes: 0, clusters: 1, total_clusters: 2, score: 0.43, downvote_ratio: 1 }],
          clusters: [{ cluster_id: 501, headline: 'Kerala Lottery Results', status: 'developing', topics: ['Lottery'], downvotes: 3, likes: 0, sources: ['wire.example'] }],
        }}
        analyticsTimeframe="24h"
        setAnalyticsTimeframe={vi.fn()}
        setConfirmAction={setConfirmAction}
        onPruneCluster={onPruneCluster}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: 'Prune' }));
    expect(setConfirmAction).toHaveBeenCalledTimes(1);
    const modalArg = setConfirmAction.mock.calls[0][0];
    modalArg.onConfirm();
    expect(onPruneCluster).toHaveBeenCalledWith(501);
  });

  it('supports Noise Gate Drops audit filter and Rescue action in OpsJobsTab', () => {
    const setEventsQuery = vi.fn();
    const onRescueRawArticle = vi.fn();
    render(
      <OpsJobsTab
        liveEvents={[
          {
            id: 77,
            feed_id: 3,
            stage: 'dedup',
            outcome: 'dropped',
            duration_ms: 4,
            error_code: 'noise_filtered',
            created_at: '2026-12-29T11:00:00Z',
            detail: 'Dropped RawArticle #412 ("Policy on Lottery Tax") by proactive noise gate (\'lottery result\').',
          },
        ]}
        eventsTotal={1}
        eventsQuery={{ q: '', stage: 'all', sort: 'newest', dateFrom: '', dateTo: '', page: 1 }}
        setEventsQuery={setEventsQuery}
        onOpenCluster={vi.fn()}
        onInspectRawArticle={vi.fn()}
        onRescueRawArticle={onRescueRawArticle}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: 'Noise Gate Drops' }));
    expect(setEventsQuery).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole('button', { name: 'Rescue' }));
    expect(onRescueRawArticle).toHaveBeenCalledWith(412, 'immediate');
  });

  it('renders DailyBriefPage with zoom-in actions and /brief route parsing', () => {
    expect(parseRoute('/brief').mode).toBe('brief');
    const onSelectArticleId = vi.fn();
    const onSelectTopic = vi.fn();
    const onSelectCountry = vi.fn();
    const onHomeCountryChange = vi.fn();

    render(
      <DailyBriefPage
        brief={{
          headline: 'Daily Brief — Dec 30, 2026',
          user_country: 'IN',
          overview_bullets: [{ text: 'Global AI safety accord signed.', cluster_ids: [10] }],
          personalized_highlights: [
            {
              article_id: 100,
              cluster_id: 10,
              headline: 'Global AI Safety Accord Signed',
              tldr: 'Major economies signed a binding pact.',
              sources_count: 4,
              relevance_reasons: ['Global Impact'],
            },
          ],
          top_countries: [{ code: 'IN', name: 'India', count: 2 }],
          top_entities: [{ entity: 'ai', entity_type: 'ORG', count: 2 }],
          sections: [
            {
              topic: 'AI & Tech',
              items: [
                {
                  article_id: 100,
                  cluster_id: 10,
                  headline: 'Global AI Safety Accord Signed',
                  tldr: 'Major economies signed a binding pact.',
                  sources_count: 4,
                },
              ],
            },
          ],
        }}
        onSelectArticleId={onSelectArticleId}
        onSelectTopic={onSelectTopic}
        onSelectCountry={onSelectCountry}
        homeCountry="IN"
        onHomeCountryChange={onHomeCountryChange}
        onBack={vi.fn()}
      />
    );

    fireEvent.change(screen.getByLabelText('Brief Region'), { target: { value: 'GB' } });
    expect(onHomeCountryChange).toHaveBeenCalledWith('GB');

    fireEvent.click(screen.getByRole('button', { name: 'Zoom #10' }));
    expect(onSelectArticleId).toHaveBeenCalledWith(100);

    fireEvent.click(screen.getByRole('button', { name: /India \(2\)/ }));
    expect(onSelectCountry).toHaveBeenCalledWith('IN');

    fireEvent.click(screen.getByRole('button', { name: /Filter Feed/ }));
    expect(onSelectTopic).toHaveBeenCalledWith('AI & Tech');
  });

  it('scrolls to source ref on citation click and submits inaccuracy flags in ArticleDetail', async () => {
    vi.useFakeTimers();
    const scrollSpy = vi.fn();
    const origGetById = document.getElementById.bind(document);
    const getByIdSpy = vi.spyOn(document, 'getElementById').mockImplementation((id) => {
      if (id === 'source-ref-1') return { scrollIntoView: scrollSpy };
      return origGetById(id);
    });
    const onFlagInaccuracy = vi.fn().mockResolvedValue({});

    render(
      <ArticleDetail
        story={{
          id: 55,
          cluster_id: 55,
          headline: 'Citation & Flag Story',
          summary: 'Rates rose [1].',
          paragraphs: ['Rates rose [1].'],
          status: 'developing',
          topics: ['Economy'],
          sources: [
            { id: 1, outlet: 'WireOne', title: 'Rate Hike', url: 'https://wire.example/1', published_at: '2026-12-30' },
          ],
          facts_timeline: [
            { entity: 'Central Bank', value: 'Raised rates', timestamp: '2026-12-30', source: 'https://wire.example/1' },
          ],
          timelines: [],
          entities: [],
          related: [],
        }}
        onBack={vi.fn()}
        onToggleLike={vi.fn()}
        onToggleBookmark={vi.fn()}
        onSelectStory={vi.fn()}
        onFlagInaccuracy={onFlagInaccuracy}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: '[1]' }));
    vi.advanceTimersByTime(80);
    expect(scrollSpy).toHaveBeenCalledWith({ behavior: 'smooth', block: 'center' });
    getByIdSpy.mockRestore();
    vi.useRealTimers();

    fireEvent.click(screen.getByLabelText('Flag summary section 1 as inaccurate'));
    fireEvent.change(screen.getByPlaceholderText(/Wrong date/i), { target: { value: 'Wrong number' } });
    fireEvent.click(screen.getByRole('button', { name: 'Submit Flag' }));
    expect(onFlagInaccuracy).toHaveBeenCalledWith(55, {
      target_type: 'summary',
      target_index: 0,
      target_excerpt: 'Rates rose [1].',
      reason: 'Wrong number',
    });
  });

  it('supports single-row and batch Retry in OpsJobsTab', () => {
    const onRetryEvents = vi.fn();
    render(
      <OpsJobsTab
        liveEvents={[
          {
            id: 91,
            feed_id: 2,
            stage: 'llm',
            outcome: 'error',
            duration_ms: 30010,
            error_code: 'InternalServerError',
            created_at: '2027-01-01T11:00:00Z',
            detail: 'RawArticle #501: Error code: 502',
          },
          {
            id: 92,
            feed_id: 2,
            stage: 'llm',
            outcome: 'error',
            duration_ms: 30015,
            error_code: 'InternalServerError',
            created_at: '2027-01-01T11:01:00Z',
            detail: 'RawArticle #502: Error code: 502',
          },
        ]}
        eventsTotal={2}
        eventsQuery={{ q: '', stage: 'all', outcome: 'all', sort: 'newest', dateFrom: '', dateTo: '', page: 1 }}
        setEventsQuery={vi.fn()}
        onOpenCluster={vi.fn()}
        onInspectRawArticle={vi.fn()}
        onRetryEvents={onRetryEvents}
      />
    );

    const retryButtons = screen.getAllByRole('button', { name: 'Retry' });
    fireEvent.click(retryButtons[0]);
    expect(onRetryEvents).toHaveBeenCalledWith({ event_ids: [91], priority: 'immediate' });

    fireEvent.change(screen.getByLabelText('Queue priority'), { target: { value: 'normal' } });
    fireEvent.click(screen.getByLabelText('Select all retryable events'));
    fireEvent.click(screen.getByRole('button', { name: 'Retry Selected (2)' }));
    expect(onRetryEvents).toHaveBeenCalledWith({ event_ids: [91, 92], priority: 'normal' });
  });

  it('preserves server-matched For You stories without client-side topic re-filtering', () => {
    render(
      <ReaderFeed
        stories={[
          {
            id: 777,
            cluster_id: 777,
            headline: 'Sensex Gains 400 Points on Bank Rally',
            summary: 'Domestic equities climbed.',
            status: 'developing',
            topics: ['Equities'],
            sources: [{ name: 'A', url: 'https://a.example' }, { name: 'B', url: 'https://b.example' }],
            updated_at: '2027-01-01T00:00:00Z',
          },
        ]}
        availableTopics={['AI & Tech', 'Stock Market', 'Science']}
        selectedTopic="All"
        setSelectedTopic={vi.fn()}
        statusFilter="all"
        setStatusFilter={vi.fn()}
        feedMode="following"
        setFeedMode={vi.fn()}
        searchQuery=""
        followedTopics={['AI & Tech', 'Stock Market', 'Science']}
        excludedTopics={[]}
        onSelectStory={vi.fn()}
        pageSize={8}
        serverPage={1}
        serverTotalCount={65}
        onServerPageChange={vi.fn()}
      />
    );

    expect(screen.getByText('Sensex Gains 400 Points on Bank Rally')).toBeInTheDocument();
  });

  it('renders suggested muted topics in ProfilePage with mute and dismiss rectification', () => {
    const onToggleExcludeTopic = vi.fn();
    const onDismissSuggestedMute = vi.fn();
    render(
      <ProfilePage
        user={{ authenticated: true, username: 'reader', is_staff: false }}
        apiConnected={true}
        followedTopics={['AI & Tech']}
        excludedTopics={[]}
        suggestedMutedTopics={[{ topic: 'Lottery', downvotes: 2, score: 0.5 }]}
        onToggleFollowTopic={vi.fn()}
        onToggleExcludeTopic={onToggleExcludeTopic}
        onDismissSuggestedMute={onDismissSuggestedMute}
        pageSize={8}
        onPageSizeChange={vi.fn()}
        sortOrder="last_modified"
        onSortOrderChange={vi.fn()}
        theme="light"
        onToggleTheme={vi.fn()}
        bookmarkedStories={[]}
        onSelectStory={vi.fn()}
        onToggleBookmark={vi.fn()}
        onOpenLogin={vi.fn()}
        onLogout={vi.fn()}
        onBack={vi.fn()}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss Lottery' }));
    expect(onDismissSuggestedMute).toHaveBeenCalledWith('Lottery');

    fireEvent.click(screen.getByRole('button', { name: 'Lottery' }));
    expect(onToggleExcludeTopic).toHaveBeenCalledWith('Lottery');
  });
});
