import { useEffect, useState } from 'react';
import {
  Badge,
  Button,
  Container,
  Dropdown,
  Form,
  InputGroup,
  Nav,
  Navbar,
  Offcanvas,
} from 'react-bootstrap';
import SumSaarLogo from './SumSaarLogo';

export default function NavbarBar({
  activeMode,
  setActiveMode,
  theme,
  toggleTheme,
  searchQuery,
  setSearchQuery,
  onOpenPrefs,
  bookmarkedCount,
  apiConnected = false,
  user = null,
  onOpenLogin,
  onLogout,
  onLogoClick,
}) {
  const [showMobileMenu, setShowMobileMenu] = useState(false);
  const [localSearch, setLocalSearch] = useState(searchQuery);
  const isSignedIn = Boolean(user && (user.authenticated || user.username));

  useEffect(() => {
    setLocalSearch(searchQuery);
  }, [searchQuery]);

  useEffect(() => {
    if (localSearch === searchQuery) return;
    const timer = setTimeout(() => setSearchQuery(localSearch), 250);
    return () => clearTimeout(timer);
  }, [localSearch, searchQuery, setSearchQuery]);

  const handleModeSwitch = (mode) => {
    setActiveMode(mode);
    setShowMobileMenu(false);
  };

  return (
    <Navbar expand="lg" sticky="top" className="sumsaar-navbar py-2">
      <Container fluid="xl">
        <Navbar.Brand
          href="/"
          onClick={(e) => {
            e.preventDefault();
            if (onLogoClick) {
              onLogoClick();
              setShowMobileMenu(false);
            } else {
              handleModeSwitch('reader');
            }
          }}
          className="fw-bold d-flex align-items-center gap-2"
          style={{ color: 'var(--text-color)' }}
        >
          <SumSaarLogo />
          <Badge
            bg={apiConnected ? 'success' : 'danger'}
            className="fw-normal d-none d-sm-inline"
            style={{ fontSize: '0.68rem' }}
          >
            {apiConnected ? 'LIVE' : 'OFFLINE'}
          </Badge>
        </Navbar.Brand>

        <div className="d-flex align-items-center gap-2 d-lg-none">
          <Button
            variant="outline-secondary"
            size="sm"
            onClick={toggleTheme}
            aria-label="Toggle theme"
          >
            <i className={theme === 'dark' ? 'bi bi-sun' : 'bi bi-moon-stars'} />
          </Button>
          <Navbar.Toggle
            aria-controls="sumsaar-offcanvas"
            onClick={() => setShowMobileMenu(true)}
          />
        </div>

        <Navbar.Offcanvas
          id="sumsaar-offcanvas"
          placement="end"
          show={showMobileMenu}
          onHide={() => setShowMobileMenu(false)}
        >
          <Offcanvas.Header closeButton>
            <Offcanvas.Title>SumSaar Navigation</Offcanvas.Title>
          </Offcanvas.Header>
          <Offcanvas.Body className="align-items-center gap-3">
            <Nav className="me-auto gap-1">
              <Nav.Link
                active={activeMode === 'reader'}
                onClick={() => handleModeSwitch('reader')}
                style={{
                  color: activeMode === 'reader' ? 'var(--accent-color)' : 'var(--text-color)',
                  fontWeight: activeMode === 'reader' ? 600 : 400,
                }}
              >
                <i className="bi bi-newspaper me-1" />
                Reader Feed
              </Nav.Link>
              <Nav.Link
                active={activeMode === 'brief'}
                onClick={() => handleModeSwitch('brief')}
                style={{
                  color: activeMode === 'brief' ? 'var(--accent-color)' : 'var(--text-color)',
                  fontWeight: activeMode === 'brief' ? 600 : 400,
                }}
              >
                <i className="bi bi-binoculars me-1" />
                Daily Brief
              </Nav.Link>
              <Nav.Link
                active={activeMode === 'map'}
                onClick={() => handleModeSwitch('map')}
                style={{
                  color: activeMode === 'map' ? 'var(--accent-color)' : 'var(--text-color)',
                  fontWeight: activeMode === 'map' ? 600 : 400,
                }}
              >
                <i className="bi bi-globe-americas me-1" />
                World Map
              </Nav.Link>
            </Nav>

            {activeMode === 'reader' && (
              <Form
                className="d-flex my-2 my-lg-0 flex-grow-1"
                style={{ maxWidth: '380px' }}
                onSubmit={(e) => e.preventDefault()}
              >
                <InputGroup size="sm">
                  <InputGroup.Text className="sumsaar-input">
                    <i className="bi bi-search" />
                  </InputGroup.Text>
                  <Form.Control
                    type="search"
                    placeholder="Search stories, topics, or events..."
                    value={localSearch}
                    onChange={(e) => setLocalSearch(e.target.value)}
                    className="sumsaar-input"
                  />
                  {localSearch && (
                    <Button
                      variant="outline-secondary"
                      onClick={() => {
                        setLocalSearch('');
                        setSearchQuery('');
                      }}
                      aria-label="Clear search"
                    >
                      <i className="bi bi-x" />
                    </Button>
                  )}
                </InputGroup>
              </Form>
            )}

            <div className="d-flex align-items-center gap-2 mt-3 mt-lg-0">
              <Button
                variant="outline-secondary"
                size="sm"
                onClick={() => {
                  onOpenPrefs();
                  setShowMobileMenu(false);
                }}
              >
                <i className="bi bi-sliders me-1" />
                Preferences
                {bookmarkedCount > 0 && (
                  <Badge bg="primary" className="ms-1">
                    {bookmarkedCount}
                  </Badge>
                )}
              </Button>
              <Button
                variant="outline-secondary"
                size="sm"
                onClick={toggleTheme}
                className="d-none d-lg-inline-flex align-items-center gap-1"
              >
                <i className={theme === 'dark' ? 'bi bi-sun' : 'bi bi-moon-stars'} />
                <span>{theme === 'dark' ? 'Light' : 'Dark'}</span>
              </Button>
              {apiConnected &&
                (isSignedIn ? (
                  <Dropdown align="end">
                    <Dropdown.Toggle
                      variant="outline-primary"
                      size="sm"
                      id="user-profile-menu"
                      className="d-inline-flex align-items-center gap-1"
                    >
                      <i className="bi bi-person-circle" />
                      <span>{user.username}</span>
                    </Dropdown.Toggle>
                    <Dropdown.Menu>
                      <Dropdown.Item onClick={() => handleModeSwitch('profile')}>
                        <i className="bi bi-person-gear me-2" />
                        Profile &amp; Topics
                      </Dropdown.Item>
                      {user?.is_staff && (
                        <Dropdown.Item onClick={() => handleModeSwitch('ops')}>
                          <i className="bi bi-cpu me-2" />
                          Operations Console
                        </Dropdown.Item>
                      )}
                      <Dropdown.Item
                        onClick={() => {
                          onOpenPrefs();
                          setShowMobileMenu(false);
                        }}
                      >
                        <i className="bi bi-sliders me-2" />
                        Quick Preferences
                      </Dropdown.Item>
                      <Dropdown.Divider />
                      <Dropdown.Item
                        className="text-danger"
                        onClick={() => {
                          onLogout();
                          setShowMobileMenu(false);
                        }}
                      >
                        <i className="bi bi-box-arrow-right me-2" />
                        Sign Out
                      </Dropdown.Item>
                    </Dropdown.Menu>
                  </Dropdown>
                ) : (
                  <Button variant="outline-primary" size="sm" onClick={onOpenLogin}>
                    <i className="bi bi-box-arrow-in-right me-1" />
                    Sign In
                  </Button>
                ))}
            </div>
          </Offcanvas.Body>
        </Navbar.Offcanvas>
      </Container>
    </Navbar>
  );
}
