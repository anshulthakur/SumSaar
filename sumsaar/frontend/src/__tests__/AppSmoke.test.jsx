import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import NavbarBar from '../components/NavbarBar';
import ArticleDetail from '../components/ArticleDetail';
import ClusterGraph from '../components/ClusterGraph';
import ProfilePage from '../components/ProfilePage';
import ReaderFeed from '../components/ReaderFeed';
import { LoginModal } from '../components/ReaderModals';
import OpsSourcesTab from '../components/ops/OpsSourcesTab';
import OpsWorkbenchTab from '../components/ops/OpsWorkbenchTab';
import OpsJobsTab, { formatDuration } from '../components/ops/OpsJobsTab';
import OpsOverviewTab from '../components/ops/OpsOverviewTab';
import OpsConfigTab from '../components/ops/OpsConfigTab';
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
    expect(screen.getByText('Operations Console')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /sign in/i })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /admin/i })).toBeInTheDocument();
  });
});

describe('ArticleDetail', () => {
  it('paginates facts timeline when more than 5 items exist', () => {
    const facts = Array.from({ length: 6 }, (_, i) => ({
      entity: `Fact ${i + 1}`,
      value: `Value ${i + 1}`,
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

    expect(screen.getByText(/Value 1/)).toBeInTheDocument();
    expect(screen.queryByText(/Value 6/)).not.toBeInTheDocument();

    const nextLink = screen.getByText('Next').closest('a');
    fireEvent.click(nextLink);

    expect(screen.getByText(/Value 6/)).toBeInTheDocument();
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
});
