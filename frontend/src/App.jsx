
import AudioAnalysis from "./pages/AudioAnalysis";
import VisionAnalysis from "./pages/VisionAnalysis";
import LiveAnalysis from "./pages/LiveAnalysis";
import { useEffect, useState } from "react";
import {
  Activity,
  AudioLines,
  BrainCircuit,
  Camera,
  ChevronDown,
  CircleHelp,
  Command,
  Cpu,
  LayoutDashboard,
  Radio,
  Settings2,
  ShieldCheck,
  Sparkles,
  Wifi,
  WifiOff,
  Zap,
  ArrowUpRight,
  Waves,
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const navigation = [
  {
    section: "WORKSPACE",
    items: [
      { id: "dashboard", label: "Overview", icon: LayoutDashboard },
      { id: "audio", label: "Audio analysis", icon: AudioLines },
      { id: "vision", label: "Vision analysis", icon: Camera },
      { id: "live", label: "Live analysis", icon: Radio },
    ],
  },
  {
    section: "PREFERENCES",
    items: [
      { id: "settings", label: "Settings", icon: Settings2 },
    ],
  },
];

const modules = [
  {
    id: "audio",
    number: "01",
    title: "Audio analysis",
    description:
      "Explore vocal patterns, acoustic features and the emotions expressed through speech.",
    detail: "VOICE INTELLIGENCE",
    icon: AudioLines,
    className: "audio-module",
  },
  {
    id: "vision",
    number: "02",
    title: "Vision analysis",
    description:
      "Observe facial expressions and discover the visual signals behind each moment.",
    detail: "VISUAL INTELLIGENCE",
    icon: Camera,
    className: "vision-module",
  },
  {
    id: "live",
    number: "03",
    title: "Live analysis",
    description:
      "Bring voice, facial expressions and spoken language together in real time.",
    detail: "REAL-TIME EXPERIENCE",
    icon: Radio,
    className: "live-module",
  },
];

function Sidebar({ activePage, onNavigate }) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-symbol">
          <Activity size={22} strokeWidth={2.1} />
        </div>
        <div className="brand-copy">
          <span className="brand-name">VOXIA</span>
          <span className="brand-subtitle">INTELLIGENCE PLATFORM</span>
        </div>
      </div>

      <button className="workspace-selector" type="button">
        <div className="workspace-avatar">V</div>
        <div className="workspace-copy">
          <strong>Voxia Workspace</strong>
          <span>Local environment</span>
        </div>
        <ChevronDown size={15} />
      </button>

      <nav className="sidebar-navigation">
        {navigation.map((group) => (
          <div className="nav-group" key={group.section}>
            <span className="nav-section-label">{group.section}</span>

            {group.items.map((item) => {
              const Icon = item.icon;

              return (
                <button
                  key={item.id}
                  type="button"
                  className={`nav-item ${
                    activePage === item.id ? "active" : ""
                  }`}
                  onClick={() => onNavigate(item.id)}
                >
                  <Icon size={18} strokeWidth={1.8} />
                  <span>{item.label}</span>
                  {item.id === "live" && (
                    <span className="nav-live-dot" />
                  )}
                </button>
              );
            })}
          </div>
        ))}
      </nav>

      <div className="sidebar-bottom">
        <div className="system-card">
          <div className="system-card-heading">
            <span className="system-indicator" />
            <span>PRIVATE BY DESIGN</span>
          </div>

          <p>
            Your voice and visual data stay on your machine.
          </p>

          <div className="system-card-footer">
            <ShieldCheck size={15} />
            <span>Local and private</span>
          </div>
        </div>

        <button
          className="help-link"
          type="button"
          onClick={() => onNavigate("settings")}
        >
          <CircleHelp size={17} />
          <span>Help & configuration</span>
        </button>

        <div className="sidebar-version">
          <span>VOXIA AI</span>
          <span>VERSION 1.0.0</span>
        </div>
      </div>
    </aside>
  );
}

function BackendStatus({ status, checking }) {
  return (
    <div
      className={`connection-status ${
        checking ? "checking" : status ? "online" : "offline"
      }`}
    >
      <span className="status-dot" />
      <span>
        {checking
          ? "Checking local system"
          : status
            ? "System operational"
            : "Backend offline"}
      </span>
    </div>
  );
}

function HeroVisual() {
  return (
    <div className="hero-art" aria-hidden="true">
      <div className="hero-art-glow" />

      <div className="hero-orbit hero-orbit-one" />
      <div className="hero-orbit hero-orbit-two" />
      <div className="hero-orbit hero-orbit-three" />

      <div className="hero-center">
        <BrainCircuit size={57} strokeWidth={1.1} />
      </div>

      <div className="hero-floating hero-floating-a">
        <AudioLines size={20} />
      </div>

      <div className="hero-floating hero-floating-b">
        <Camera size={20} />
      </div>

      <div className="hero-floating hero-floating-c">
        <Waves size={20} />
      </div>

      <span className="hero-art-caption">THREE SIGNALS · ONE VIEW</span>
    </div>
  );
}

function Dashboard({ backendOnline, checking, onNavigate }) {
  return (
    <>
      <section className="dashboard-intro">
        <div>
          <div className="eyebrow">
            <span className="eyebrow-line" />
            YOUR INTELLIGENCE SPACE
          </div>

          <h1>
            A deeper way
            <br />
            to understand <em>expression.</em>
          </h1>

          <p className="intro-description">
            Discover the subtle signals behind voice, facial expressions
            and spoken language — all in one private environment.
          </p>
        </div>

        <BackendStatus status={backendOnline} checking={checking} />
      </section>

      <section className="welcome-panel">
        <div className="welcome-content">
          <div className="welcome-label">
            <Sparkles size={15} />
            MEET VOXIA AI
          </div>

          <h2>
            Beyond what is said.
            <br />
            Into how it is expressed.
          </h2>

          <p>
            Explore expression through intelligent audio and visual
            analysis, or experience both together in real time.
          </p>

          <button
            className="primary-button"
            type="button"
            onClick={() => onNavigate("live")}
          >
            <Radio size={16} />
            Start live experience
            <ArrowUpRight size={15} />
          </button>
        </div>

        <HeroVisual />

        <div className="welcome-index">VOXIA / 001</div>
      </section>

      <section className="modules-section">
        <div className="section-heading">
          <div>
            <span className="section-kicker">EXPLORE VOXIA</span>
            <h2>Choose your experience</h2>
            <p>Three ways to explore observable expressions.</p>
          </div>

          <span className="section-count">03 EXPERIENCES</span>
        </div>

        <div className="module-grid">
          {modules.map((module) => {
            const Icon = module.icon;

            return (
              <button
                className={`module-card ${module.className}`}
                key={module.id}
                type="button"
                onClick={() => onNavigate(module.id)}
              >
                <div className="module-card-top">
                  <div className="module-icon">
                    <Icon size={21} strokeWidth={1.7} />
                  </div>

                  <span className="module-number">{module.number}</span>
                </div>

                <div className="module-card-content">
                  <span className="module-tag">{module.detail}</span>
                  <h3>{module.title}</h3>
                  <p>{module.description}</p>
                </div>

                <div className="module-card-footer">
                  <span>Explore module</span>
                  <span className="module-arrow">
                    <ArrowUpRight size={17} />
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      <section className="bottom-grid">
        <div className="panel activity-panel">
          <div className="panel-heading">
            <div>
              <span className="section-kicker">YOUR WORKSPACE</span>
              <h3>Recent activity</h3>
            </div>
            <Activity size={19} />
          </div>

          <div className="empty-state">
            <div className="empty-state-icon">
              <Command size={20} />
            </div>
            <strong>Your story starts here</strong>
            <p>
              Your analysis sessions will appear here when you start
              exploring Voxia.
            </p>
          </div>
        </div>

        <div className="panel system-panel">
          <div className="panel-heading">
            <div>
              <span className="section-kicker">BEHIND THE EXPERIENCE</span>
              <h3>Local environment</h3>
            </div>
            <Cpu size={19} />
          </div>

          <div className="system-row">
            <div className="system-row-icon">
              <Zap size={16} />
            </div>

            <div className="system-row-copy">
              <strong>AI backend</strong>
              <span>Local FastAPI service</span>
            </div>

            <span
              className={`mini-status ${
                checking ? "neutral" : backendOnline ? "good" : "bad"
              }`}
            >
              {checking ? "CHECKING" : backendOnline ? "ONLINE" : "OFFLINE"}
            </span>
          </div>

          <div className="system-row">
            <div className="system-row-icon">
              <Radio size={16} />
            </div>

            <div className="system-row-copy">
              <strong>Live connection</strong>
              <span>Realtime WebSocket</span>
            </div>

            <span className="mini-status neutral">READY</span>
          </div>

          <div className="system-row">
            <div className="system-row-icon">
              <ShieldCheck size={16} />
            </div>

            <div className="system-row-copy">
              <strong>Data environment</strong>
              <span>On-device processing</span>
            </div>

            <span className="mini-status good">PRIVATE</span>
          </div>
        </div>
      </section>
    </>
  );
}

function SettingsPage({ onNavigate }) {
  return (
    <div className="placeholder-page">
      <div className="eyebrow">
        <span className="eyebrow-line" />
        PREFERENCES / CONFIGURATION
      </div>

      <div className="placeholder-icon">
        <Settings2 size={28} />
      </div>

      <h1>Settings</h1>

      <p>
        Your Voxia environment is designed to run locally on your machine.
      </p>

      <div className="placeholder-notice">
        <ShieldCheck size={19} />
        <div>
          <strong>Private local environment</strong>
          <span>
            Your analysis data stays within your local application.
          </span>
        </div>
      </div>

      <button
        className="secondary-button"
        type="button"
        onClick={() => onNavigate("dashboard")}
      >
        Back to overview
      </button>
    </div>
  );
}

export default function App() {
  const [activePage, setActivePage] = useState("dashboard");
  const [backendOnline, setBackendOnline] = useState(false);
  const [checking, setChecking] = useState(true);

  useEffect(() => {
    let mounted = true;

    const checkBackend = async () => {
      try {
        const response = await fetch(`${API_URL}/health`, {
          method: "GET",
          cache: "no-store",
        });

        if (!response.ok) {
          throw new Error("Backend health check failed");
        }

        if (mounted) setBackendOnline(true);
      } catch {
        if (mounted) setBackendOnline(false);
      } finally {
        if (mounted) setChecking(false);
      }
    };

    checkBackend();
    const interval = setInterval(checkBackend, 10000);

    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  const pageTitles = {
    dashboard: "Overview",
    audio: "Audio analysis",
    vision: "Vision analysis",
    live: "Live analysis",
    settings: "Settings",
  };

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
      />

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Voxia</span>
            <span className="breadcrumb-separator">/</span>
            <strong>{pageTitles[activePage] || "Overview"}</strong>
          </div>

          <div className="topbar-right">
            <div className="environment-label">
              <span className="environment-dot" />
              LOCAL INSTANCE
            </div>

            <div className="topbar-divider" />

            <div className="user-avatar" title="Voxia workspace">
              V
            </div>
          </div>
        </header>

        <div className="page-content">
          {activePage === "dashboard" ? (
            <Dashboard
              backendOnline={backendOnline}
              checking={checking}
              onNavigate={setActivePage}
            />
          ) : activePage === "audio" ? (
            <AudioAnalysis />
          ) : activePage === "vision" ? (
            <VisionAnalysis />
          ) : activePage === "live" ? (
            <LiveAnalysis />
          ) : (
            <SettingsPage onNavigate={setActivePage} />
          )}

          <footer className="app-footer">
            <span>
              VOXIA AI <span className="footer-separator">·</span>
              MULTIMODAL EXPRESSION ANALYSIS
            </span>
            <span>LOCAL PROCESSING ENVIRONMENT</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
