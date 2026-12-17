import React, { useState } from 'react';
import { NavLink, Link, useLocation } from 'react-router-dom';
import { Menu, X } from 'lucide-react';

function LegalIntelligenceLogo(): React.JSX.Element {
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      {/* Central Pillar / Scale Balance Beam */}
      <path d="M12 3V21" stroke="#38BDF8" strokeWidth="2" strokeLinecap="round" />
      <path d="M4 7H20" stroke="#38BDF8" strokeWidth="2" strokeLinecap="round" />
      
      {/* Left Scale Pan */}
      <path d="M4 7L2 13H6L4 7Z" stroke="#93C5FD" strokeWidth="1.5" strokeLinejoin="round" />
      
      {/* Right Scale Pan (Balanced / Predictive Node) */}
      <path d="M20 7L18 13H22L20 7Z" stroke="#93C5FD" strokeWidth="1.5" strokeLinejoin="round" />
      
      {/* Central Fulcrum Crown */}
      <circle cx="12" cy="4" r="1.5" fill="#38BDF8" />
      <path d="M8 21H16" stroke="#38BDF8" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

export default function Navbar(): React.JSX.Element {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const location = useLocation();

  const navLinks = [
    { path: '/precedents', label: 'Precedent Database' },
    { path: '/duration', label: 'Duration & Settlement' },
    { path: '/outcome', label: 'Outcome Prediction' },
  ];

  return (
    <header className="border-b border-border bg-app-panel/95 backdrop-blur-md sticky top-0 z-50">
      <div className="max-w-[1400px] mx-auto px-4 sm:px-6 h-12 grid grid-cols-[auto_1fr] md:grid-cols-[1fr_auto_1fr] items-center">
        {/* Left: Brand Logo & Title */}
        <div className="flex items-center">
          <Link 
            to="/" 
            className="no-underline text-text-main flex items-center gap-2 group"
            onClick={() => setMobileMenuOpen(false)}
          >
            <div className="transition-transform duration-200 group-hover:scale-105">
              <LegalIntelligenceLogo />
            </div>
            <span className="text-[14.5px] font-bold tracking-tight text-text-heading group-hover:text-brand-blue transition-colors">
              NyayaPredict
            </span>
          </Link>
        </div>

        {/* Center: Desktop Navigation Links */}
        <nav className="hidden md:flex items-center h-full gap-1 justify-self-center">
          {navLinks.map(({ path, label }) => (
            <NavLink 
              key={path}
              to={path}
              className={({ isActive }) => 
                `flex items-center h-12 px-3.5 text-[13px] font-medium transition-all duration-150 border-b-2 ${
                  isActive 
                    ? 'text-text-heading border-brand-blue font-semibold' 
                    : 'text-text-muted border-transparent hover:text-text-main hover:border-border'
                }`
              }
            >
              {label}
            </NavLink>
          ))}
        </nav>

        {/* Right: Mobile Menu Toggle Button & Desktop Balance Spacer */}
        <div className="flex justify-end items-center">
          <button
            type="button"
            className="md:hidden p-1.5 text-text-muted hover:text-text-heading hover:bg-app-hover rounded transition-colors"
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            aria-label="Toggle navigation menu"
          >
            {mobileMenuOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </div>

      {/* Mobile Dropdown Menu */}
      {mobileMenuOpen && (
        <div className="md:hidden border-t border-border bg-app-panel px-4 py-2 space-y-1 shadow-lg animate-in slide-in-from-top-2 duration-150">
          {navLinks.map(({ path, label }) => {
            const isActive = location.pathname === path;
            return (
              <Link
                key={path}
                to={path}
                onClick={() => setMobileMenuOpen(false)}
                className={`block px-3 py-2 rounded text-[13px] font-medium transition-colors ${
                  isActive 
                    ? 'bg-brand-blue/10 text-brand-blue font-semibold border-l-2 border-brand-blue' 
                    : 'text-text-muted hover:text-text-heading hover:bg-app-hover'
                }`}
              >
                {label}
              </Link>
            );
          })}
        </div>
      )}
    </header>
  );
}
