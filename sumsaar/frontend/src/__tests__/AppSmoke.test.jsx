import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import NavbarBar from '../components/NavbarBar';
import ArticleDetail from '../components/ArticleDetail';
import ProfilePage from '../components/ProfilePage';
import ReaderFeed from '../components/ReaderFeed';
import OpsSourcesTab from '../components/ops/OpsSourcesTab';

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
