import React from 'react';
import { useTranslation } from 'react-i18next';
import {
  Brain,
  Home as HomeIcon,
  Camera,
  Film,
  Video,
  Eye,
  Layers,
  ClipboardList,
  FileCheck2,
  FileText,
  Microscope
} from 'lucide-react';

export type SimpleNavTab =
  | 'home'
  | 'photo'
  | 'video-upload'
  | 'video'
  | 'eye-gaze'
  | 'combined'
  | 'about'
  | 'assessment'
  | 'results'
  | 'reports'
  | 'research-ml';

interface NavbarProps {
  currentTab: SimpleNavTab;
  onSelectTab: (tab: SimpleNavTab) => void;
  systemStatus?: string;
}

export const Navbar: React.FC<NavbarProps> = ({
  currentTab,
  onSelectTab,
}) => {
  const { t, i18n } = useTranslation();

  const navItems: {
    id: SimpleNavTab;
    label: string;
    icon: React.ReactNode;
  }[] = [
    { id: 'home', label: t('home') || 'Home', icon: <HomeIcon className="w-3.5 h-3.5" /> },
    { id: 'photo', label: 'Photo', icon: <Camera className="w-3.5 h-3.5" /> },
    { id: 'video-upload', label: 'Video', icon: <Film className="w-3.5 h-3.5" /> },
    { id: 'video', label: 'Live Camera', icon: <Video className="w-3.5 h-3.5" /> },
    { id: 'eye-gaze', label: 'Eye-Gaze', icon: <Eye className="w-3.5 h-3.5" /> },
    { id: 'assessment', label: 'Assessments', icon: <ClipboardList className="w-3.5 h-3.5" /> },
    { id: 'combined', label: 'Combined', icon: <Layers className="w-3.5 h-3.5" /> },
    { id: 'results', label: t('results') || 'Results', icon: <FileCheck2 className="w-3.5 h-3.5" /> },
    { id: 'reports', label: t('reports') || 'Reports', icon: <FileText className="w-3.5 h-3.5" /> },
    { id: 'research-ml', label: 'Research ML', icon: <Microscope className="w-3.5 h-3.5" /> },
  ];

  return (
    <header className="sticky top-0 z-50 bg-white/95 backdrop-blur-md border-b border-slate-200 shadow-xs">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-2.5 flex items-center justify-between gap-4">
        <div
          onClick={() => onSelectTab('home')}
          className="flex items-center gap-3 cursor-pointer group flex-shrink-0"
        >
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-teal-600 to-sky-600 flex items-center justify-center text-white shadow-md shadow-teal-600/20 group-hover:scale-105 transition-transform">
            <Brain className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-1.5">
              <span className="font-extrabold text-slate-900 text-lg tracking-tight">NeuroScreen</span>
              <span className="bg-teal-100 text-teal-800 text-[10px] font-black px-1.5 py-0.5 rounded tracking-wide uppercase">AI</span>
            </div>
            <p className="text-[11px] text-slate-500 font-medium">Research-based developmental screening support</p>
          </div>
        </div>

        <div className="flex items-center gap-3 flex-shrink-0">
          <div className="flex items-center gap-2 bg-slate-50 border border-slate-200 rounded-xl px-2.5 py-1.5">
            <span className="text-sm">🌐</span>
            <select
              value={i18n.language?.split('-')[0] || 'en'}
              onChange={(e) => i18n.changeLanguage(e.target.value)}
              className="bg-transparent text-xs font-semibold text-slate-700 focus:outline-none cursor-pointer"
              aria-label="Select language"
            >
              <option value="en">English</option>
              <option value="kn">ಕನ್ನಡ</option>
              <option value="hi">हिन्दी</option>
              <option value="te">తెలుగు</option>
              <option value="ta">தமிழ்</option>
            </select>
          </div>

          <div
            className="hidden sm:flex items-center gap-1.5 text-[11px] font-semibold text-emerald-700 bg-emerald-50 border border-emerald-200 px-2.5 py-1.5 rounded-lg"
            title="Private browser-isolated screening session"
          >
            <span className="w-2 h-2 rounded-full bg-emerald-500" />
            <span>Open Screening</span>
          </div>
        </div>
      </div>

      {/* Primary Feature & Screening Navigation Bar (Always visible, never clipped) */}
      <div className="bg-slate-50/90 border-t border-slate-200">
        <nav
          aria-label="Primary Navigation"
          className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-2 flex flex-wrap items-center gap-1.5 overflow-x-auto"
        >
          {navItems.map((item) => {
            const isActive = currentTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold whitespace-nowrap transition-all ${
                  isActive
                    ? 'bg-teal-600 text-white shadow-xs'
                    : 'text-slate-700 hover:text-slate-950 bg-white border border-slate-200 hover:border-teal-300'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
};
