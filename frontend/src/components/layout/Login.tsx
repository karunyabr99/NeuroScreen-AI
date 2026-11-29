import React from 'react';

interface LoginProps {
  onLogin?: () => void;
}

/**
 * Login screen removed: NeuroScreen AI opens directly into the Home dashboard
 * using isolated, consent-gated browser sessions without requiring user credentials.
 */
export const Login: React.FC<LoginProps> = () => null;
