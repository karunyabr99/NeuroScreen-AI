import React, { useEffect, useState } from 'react';
import { ShieldCheck, ShieldAlert, UserPlus, CheckCircle2, Info } from 'lucide-react';
import { api } from '../../services/api';
import { Patient } from '../../types';

interface ParticipantConsentBarProps {
  selectedPatientId: string;
  onSelectPatient: (patient: Patient | null) => void;
}

export const ParticipantConsentBar: React.FC<ParticipantConsentBarProps> = ({
  selectedPatientId,
  onSelectPatient,
}) => {
  const [patients, setPatients] = useState<Patient[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [showCreateForm, setShowCreateForm] = useState<boolean>(false);
  const [creating, setCreating] = useState<boolean>(false);
  const [granting, setGranting] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Quick intake form state
  const [anonId, setAnonId] = useState<string>(
    `CHILD-${Math.floor(1000 + Math.random() * 9000)}`
  );
  const [ageMonths, setAgeMonths] = useState<number>(24);
  const [sex, setSex] = useState<string>('Prefer not to say');
  const [guardianRel, setGuardianRel] = useState<string>('Parent');
  const [ethicsRef, setEthicsRef] = useState<string>('');
  const [consentVersion, setConsentVersion] = useState<string>('NS-ICF-v1.0');
  const [consentChecked, setConsentChecked] = useState<boolean>(false);

  const loadPatients = async (preferId?: string) => {
    setLoading(true);
    try {
      const list = await api.listPatients();
      setPatients(list);
      const target =
        list.find((p) => p.id === (preferId || selectedPatientId)) ||
        list.find((p) => p.consent_status === 'granted') ||
        list[0] ||
        null;
      onSelectPatient(target);
      if (list.length === 0) {
        setShowCreateForm(true);
      }
    } catch (err: any) {
      setErrorMsg(err?.message || 'Unable to load participant records.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadPatients();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const currentPatient = patients.find((p) => p.id === selectedPatientId) || null;
  const isConsented = currentPatient?.consent_status === 'granted';
  const isWithdrawn = currentPatient?.consent_status === 'withdrawn';
  const isUnder12m = (currentPatient?.age_months ?? 0) < 12;

  const handleQuickCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!consentChecked) {
      setErrorMsg('Verified guardian consent must be checked before registering participant.');
      return;
    }
    if (!ethicsRef.trim()) {
      setErrorMsg('Institutional IRB / Ethics Protocol Reference is required before granting real participant consent.');
      return;
    }
    setCreating(true);
    setErrorMsg(null);
    try {
      const created = await api.createPatient({
        anonymized_id: anonId.trim() || `CHILD-${Date.now().toString().slice(-4)}`,
        age_months: Math.max(0, Math.min(36, Number(ageMonths) || 0)),
        biological_sex: sex,
        referral_source: 'OpenCV Studio Intake',
        consent_status: 'pending',
        is_synthetic: false,
      });
      await api.updateConsent(created.id, {
        consent_status: 'granted',
        assent_status: 'not_applicable',
        guardian_relationship: guardianRel,
        ethics_approval_ref: ethicsRef.trim(),
        protocol_version: 'NS-DATA-COLL-v1.0',
        consent_version: consentVersion.trim() || 'NS-ICF-v1.0',
        notes: 'Guardian consent verified in OpenCV visual observation workflow.',
      });
      setShowCreateForm(false);
      setAnonId(`CHILD-${Math.floor(1000 + Math.random() * 9000)}`);
      setConsentChecked(false);
      await loadPatients(created.id);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Failed to register participant.');
    } finally {
      setCreating(false);
    }
  };

  const handleVerifyConsent = async () => {
    if (!currentPatient) return;
    if (!currentPatient.is_synthetic && !(ethicsRef.trim() || currentPatient.ethics_approval_ref)) {
      setErrorMsg('Enter an approved Institutional IRB / Ethics Protocol Reference before confirming real participant consent.');
      return;
    }
    setGranting(true);
    setErrorMsg(null);
    try {
      await api.updateConsent(currentPatient.id, {
        consent_status: 'granted',
        guardian_relationship: currentPatient.guardian_relationship || 'Parent',
        ethics_approval_ref: ethicsRef.trim() || currentPatient.ethics_approval_ref || undefined,
        consent_version: consentVersion.trim() || 'NS-ICF-v1.0',
        notes: 'Guardian consent verified prior to OpenCV recording/upload.',
      });
      await loadPatients(currentPatient.id);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Failed to verify guardian consent.');
    } finally {
      setGranting(false);
    }
  };

  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-xs space-y-3">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div className="flex items-center gap-3 flex-1 min-w-0">
          <div
            className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 ${
              isConsented
                ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                : 'bg-amber-50 text-amber-700 border border-amber-200'
            }`}
          >
            {isConsented ? <ShieldCheck className="w-5 h-5" /> : <ShieldAlert className="w-5 h-5" />}
          </div>
          <div className="min-w-0 flex-1">
            <label className="text-[11px] font-bold uppercase tracking-wider text-slate-500 block">
              De-Identified Participant (0–36 Months) & Guardian Consent
            </label>
            <div className="flex flex-wrap items-center gap-2 mt-1">
              <select
                disabled={loading}
                value={selectedPatientId}
                onChange={(e) => {
                  const found = patients.find((p) => p.id === e.target.value) || null;
                  onSelectPatient(found);
                }}
                className="text-sm font-semibold text-slate-900 bg-slate-50 border border-slate-300 rounded-lg px-3 py-1.5 min-w-[220px] focus:outline-none focus:ring-2 focus:ring-teal-500"
              >
                {patients.length === 0 && <option value="">No participant profiles yet</option>}
                {patients.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.anonymized_id} — {p.age_months}m ({p.consent_status}){p.is_synthetic ? ' [SYNTHETIC TEST DATA]' : ''}
                  </option>
                ))}
              </select>

              {currentPatient && (
                <span
                  className={`text-xs font-bold px-2.5 py-1 rounded-full ${
                    isConsented
                      ? 'bg-emerald-100 text-emerald-800'
                      : isWithdrawn
                      ? 'bg-rose-100 text-rose-800'
                      : 'bg-amber-100 text-amber-800'
                  }`}
                >
                  Consent: {(currentPatient.consent_status || 'pending').toUpperCase()}
                </span>
              )}

              {currentPatient && currentPatient.consent_status === 'pending' && (
                <div className="flex flex-wrap items-center gap-1.5">
                  {!currentPatient.is_synthetic && (
                    <input
                      type="text"
                      value={ethicsRef}
                      onChange={(e) => setEthicsRef(e.target.value)}
                      placeholder="IRB / Ethics Ref *"
                      className="text-xs bg-white border border-slate-300 rounded-lg px-2 py-1.5 w-36"
                    />
                  )}
                  <button
                    type="button"
                    onClick={handleVerifyConsent}
                    disabled={granting}
                    className="text-xs font-semibold px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white transition-colors"
                  >
                    {granting ? 'Verifying...' : 'Confirm Guardian Consent'}
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            disabled={creating}
            onClick={async () => {
              setCreating(true);
              setErrorMsg(null);
              try {
                const created = await api.createSyntheticTestParticipant({
                  age_months: 24,
                  biological_sex: 'male',
                  label: 'Developer Synthetic Test Profile (24m)',
                });
                await loadPatients(created.id);
              } catch (err: any) {
                setErrorMsg(err?.message || 'Failed to create synthetic test profile.');
              } finally {
                setCreating(false);
              }
            }}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold bg-purple-50 hover:bg-purple-100 text-purple-800 border border-purple-200 transition-colors"
            title="Create an isolated SYN-TEST profile for safe development testing without real child data"
          >
            <span>Dev Test Profile (Synthetic)</span>
          </button>

          <button
            type="button"
            onClick={() => setShowCreateForm((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-800 transition-colors"
          >
            <UserPlus className="w-4 h-4" />
            <span>{showCreateForm ? 'Close New Profile' : 'New Participant Profile'}</span>
          </button>
        </div>
      </div>

      {currentPatient?.is_synthetic && (
        <div className="flex items-start gap-2.5 px-3.5 py-2.5 rounded-xl bg-purple-50 border border-purple-300 text-purple-950 text-xs">
          <Info className="w-4 h-4 shrink-0 mt-0.5 text-purple-700" />
          <div>
            <strong>DEVELOPMENT TESTING MODE — SYNTHETIC TEST DATA:</strong>{' '}
            Profile <span className="font-mono font-bold">{currentPatient.anonymized_id}</span> is tagged{' '}
            <code className="bg-purple-100 px-1 rounded">is_synthetic=true</code> and is strictly excluded from real clinical research cohorts and ML training.
          </div>
        </div>
      )}

      {isUnder12m && currentPatient && (
        <div className="flex items-start gap-2.5 px-3.5 py-2.5 rounded-xl bg-sky-50 border border-sky-200 text-sky-900 text-xs">
          <Info className="w-4 h-4 shrink-0 mt-0.5 text-sky-600" />
          <div>
            <strong>Under 12 Months Notice ({currentPatient.age_months} months):</strong>{' '}
            Visual analysis for infants under 12 months is recorded for{' '}
            <strong>observation only</strong> and must not be scored by toddler screening models.
          </div>
        </div>
      )}

      {isWithdrawn && (
        <div className="px-3.5 py-2.5 rounded-xl bg-rose-50 border border-rose-200 text-rose-900 text-xs font-medium">
          Guardian consent has been withdrawn for this participant. Media capture, upload, streaming, and PDF export are blocked.
        </div>
      )}

      {errorMsg && (
        <div className="px-3.5 py-2 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs">
          {errorMsg}
        </div>
      )}

      {showCreateForm && (
        <form
          onSubmit={handleQuickCreate}
          className="mt-2 pt-3 border-t border-slate-200 grid grid-cols-1 md:grid-cols-4 gap-3 bg-slate-50/70 p-3.5 rounded-xl"
        >
          <div>
            <label className="block text-[11px] font-semibold text-slate-600 mb-1">
              De-Identified ID
            </label>
            <input
              type="text"
              required
              value={anonId}
              onChange={(e) => setAnonId(e.target.value)}
              className="w-full text-xs bg-white border border-slate-300 rounded-lg px-2.5 py-2"
              placeholder="CHILD-001"
            />
          </div>
          <div>
            <label className="block text-[11px] font-semibold text-slate-600 mb-1">
              Age (0–36 Months)
            </label>
            <input
              type="number"
              min={0}
              max={36}
              required
              value={ageMonths}
              onChange={(e) => setAgeMonths(Number(e.target.value))}
              className="w-full text-xs bg-white border border-slate-300 rounded-lg px-2.5 py-2"
            />
          </div>
          <div>
            <label className="block text-[11px] font-semibold text-slate-600 mb-1">
              Guardian / Relationship
            </label>
            <select
              value={guardianRel}
              onChange={(e) => setGuardianRel(e.target.value)}
              className="w-full text-xs bg-white border border-slate-300 rounded-lg px-2.5 py-2"
            >
              <option value="Parent">Parent / Mother / Father</option>
              <option value="Legal Guardian">Legal Guardian</option>
            </select>
          </div>
          <div>
            <label className="block text-[11px] font-semibold text-slate-600 mb-1">
              Sex
            </label>
            <select
              value={sex}
              onChange={(e) => setSex(e.target.value)}
              className="w-full text-xs bg-white border border-slate-300 rounded-lg px-2.5 py-2"
            >
              <option value="Prefer not to say">Prefer not to say</option>
              <option value="Male">Male</option>
              <option value="Female">Female</option>
            </select>
          </div>

          <div className="md:col-span-2">
            <label className="block text-[11px] font-semibold text-slate-600 mb-1">
              Approved IRB / Ethics Protocol Ref (Required)
            </label>
            <input
              type="text"
              required
              value={ethicsRef}
              onChange={(e) => setEthicsRef(e.target.value)}
              placeholder="e.g., IRB-2026-NS-01"
              className="w-full text-xs bg-white border border-slate-300 rounded-lg px-2.5 py-2"
            />
          </div>
          <div className="md:col-span-2">
            <label className="block text-[11px] font-semibold text-slate-600 mb-1">
              Approved Consent Version
            </label>
            <input
              type="text"
              required
              value={consentVersion}
              onChange={(e) => setConsentVersion(e.target.value)}
              placeholder="NS-ICF-v1.0"
              className="w-full text-xs bg-white border border-slate-300 rounded-lg px-2.5 py-2"
            />
          </div>

          <div className="md:col-span-3 flex items-start gap-2 pt-1">
            <input
              id="quick-consent-checkbox"
              type="checkbox"
              checked={consentChecked}
              onChange={(e) => setConsentChecked(e.target.checked)}
              className="mt-0.5 w-4 h-4 rounded text-teal-600"
            />
            <label htmlFor="quick-consent-checkbox" className="text-xs text-slate-700 leading-snug">
              <strong>Informed Guardian Consent Verified:</strong> Parent/legal guardian consents to private
              OpenCV visual observation intake (photos/videos stored privately without public URLs).
            </label>
          </div>
          <div className="flex justify-end items-center">
            <button
              type="submit"
              disabled={creating}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-teal-600 hover:bg-teal-700 disabled:bg-slate-400 text-white text-xs font-bold"
            >
              <CheckCircle2 className="w-4 h-4" />
              <span>{creating ? 'Saving...' : 'Register & Grant Consent'}</span>
            </button>
          </div>
        </form>
      )}
    </div>
  );
};
