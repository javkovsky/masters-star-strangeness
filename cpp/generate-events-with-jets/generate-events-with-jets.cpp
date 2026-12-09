#include "Pythia8/Pythia.h"

#include "fastjet/ClusterSequence.hh"
#include "fastjet/ClusterSequenceArea.hh"
#include "fastjet/Selector.hh"
#include "fastjet/tools/JetMedianBackgroundEstimator.hh"

#include "TFile.h"
#include "TTree.h"

#include <vector>
#include <string>
#include <cmath>

// define a C++ structure for storing jets -- we store raw and AB-method-corrected jet pT, eta, phi, and mass
struct JetsEvent {
    std::vector<float> jet_pT_raw, jet_pT_corr, jet_eta, jet_phi, jet_mass;

    void clear() {
        jet_pT_raw.clear();
        jet_pT_corr.clear();
        jet_eta.clear();
        jet_phi.clear();
        jet_mass.clear();
    }

    void reserve(int nJets) {
        jet_pT_raw.reserve(nJets);
        jet_pT_corr.reserve(nJets);
        jet_eta.reserve(nJets);
        jet_phi.reserve(nJets);
        jet_mass.reserve(nJets);
    }
};

// define the function for event generation
void generate_events_with_jets(
    
    // PYTHIA8 arguments
    int nEvents, 
    int nEventInit, 
    double pT_hat_min,
    double pT_hat_max,
    int seed, 
    const std::string& out_file_name,

    // FastJet arguments
    const std::vector<double>& jet_radii,
    double jet_pT_min
) {
    using namespace fastjet;

    // -------------
    // PYTHIA8 SETUP
    // -------------

    Pythia8::Pythia pythia;

    pythia.readString("Beams:idA = 2212"); // proton
    pythia.readString("Beams:idB = 2212"); // proton
    pythia.readString("Beams:eCM = 200."); // collision energy in GeV

    //pythia.readString("Tune:pp = 33"); // the Detroit tune for RHIC
    pythia.readString("Tune:pp = 14"); // the Monash tune

    // generate minimum bias events
    // pythia.readString("SoftQCD:nonDiffractive = on"); 

    // generate hard events
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhaseSpace:pTHatMin = " + std::to_string(pT_hat_min));
    pythia.readString("PhaseSpace:pTHatMax = " + std::to_string(pT_hat_max));
    
    pythia.readString("PartonLevel:MPI = on"); // enable multi-parton interactions
    pythia.readString("PartonLevel:ISR = on"); // enable initial state radiation
    pythia.readString("PartonLevel:FSR = on"); // enable final state radiation
    pythia.readString("HadronLevel:Decay = on"); // enable decay of hadronization products

    pythia.readString("Random:setSeed = on"); // enable random seed setting
    pythia.readString("Random:seed = " + std::to_string(seed)); // set random seed to 0 (random every time) or to a specific value for reproducibility

    pythia.init(); // initialize PYTHIA8

    // --------------------------
    // ROOT TFile & TTree SETUP
    // --------------------------

    TFile* file = new TFile(out_file_name.c_str(), "RECREATE"); // create a .root file
    TTree* tree = new TTree("events_with_jets", ("pp 200 GeV events, min 1 jet, " + std::to_string(pT_hat_min) + " < pT_hat < " + std::to_string(pT_hat_max)).c_str()); // create the tree

    // ALLOCATE MEMORY FOR BRANCHES
    // scalars
    unsigned long long event_id = nEventInit;
    float pT_hat;

    // vectors
    std::vector<float> pT, eta, phi, mass;
    std::vector<int> pdg_id;
    
    std::vector<PseudoJet> particles;

    int nRadii = jet_radii.size();
    std::vector<JetsEvent> jets_by_radius(nRadii); // we have multiple sets of jets in an event depending on the number of jet radii

    // CREATE PARTICLE BRANCHES
    tree -> Branch("event_id", &event_id);
    tree -> Branch("pT_hat", &pT_hat);
    tree -> Branch("pT", &pT);
    tree -> Branch("eta", &eta);
    tree -> Branch("phi", &phi);
    tree -> Branch("mass", &mass);
    tree -> Branch("pdg_id", &pdg_id);

    // -------------
    // FASTJET SETUP
    // -------------

    // set STAR TPC acceptance
    const double eta_acceptance = 1.0;

    // set up ghosts for the jet_pT correction (AB method): uniformly distribute a lot of ghost particles (with infinitesimal pT and area 0.01) across the eta-phi plane
    GhostedAreaSpec area_spec(eta_acceptance);

    // define areas for each jet clustering: each ghost particle occupies an area of 0.01 --> jet area = number of ghosts in the clustered jet * 0.01
    AreaDefinition area_def(active_area, area_spec); // for anti-kT clustering (active_area ... we discard the ghosts from the final result)
    AreaDefinition bkg_area_def(active_area_explicit_ghosts, area_spec); // for kT clustering (background -- we keep the ghosts in the final result)

    // create vectors for jet definitions, selectors, and background estimators (AB method)
    std::vector<JetDefinition> jet_defs;
    std::vector<Selector> jet_selectors;
    std::vector<JetMedianBackgroundEstimator> bkg_estimators;
    
    jet_defs.reserve(nRadii);
    jet_selectors.reserve(nRadii);
    bkg_estimators.reserve(nRadii);

    // loop over jet radii
    for (int iRadius = 0; iRadius < nRadii; iRadius++){
        double jet_radius = jet_radii[iRadius];

        // define maximum jet_eta
        double jet_eta_max = eta_acceptance - jet_radius;

        // create jet definitions for the anti-kT clustering
        jet_defs.emplace_back(antikt_algorithm, jet_radius);

        // create jet selectors for maximal eta: |jet eta| < eta acceptance - jet radius
        jet_selectors.push_back(SelectorAbsEtaMax(jet_eta_max));

        // create background estimators for the pT correction
        JetDefinition bkg_jet_def(kt_algorithm, jet_radius); 
        Selector bkg_selector((!SelectorNHardest(2)) * SelectorAbsEtaMax(jet_eta_max)); // first, keep jets only within |jet eta| < eta acceptance - jet radius; then, discard 2 hardest jets
        bkg_estimators.emplace_back(bkg_selector, bkg_jet_def, bkg_area_def);

        // convert jet_radius to int
        //  - static_cast converts a double to an int
        //  - if 0.3 * 10 outputs 2.99999, we ensure the result is 3 by using std::round
        int jet_radius_int = static_cast<int>(std::round(jet_radii[iRadius] * 10));

        // CREATE JET BRANCHES
        tree -> Branch(("jet_pT_raw_R0" + std::to_string(jet_radius_int)).c_str(), &jets_by_radius[iRadius].jet_pT_raw);
        tree -> Branch(("jet_pT_corr_R0" + std::to_string(jet_radius_int)).c_str(), &jets_by_radius[iRadius].jet_pT_corr);
        tree -> Branch(("jet_eta_R0" + std::to_string(jet_radius_int)).c_str(), &jets_by_radius[iRadius].jet_eta);
        tree -> Branch(("jet_phi_R0" + std::to_string(jet_radius_int)).c_str(), &jets_by_radius[iRadius].jet_phi);
        tree -> Branch(("jet_mass_R0" + std::to_string(jet_radius_int)).c_str(), &jets_by_radius[iRadius].jet_mass);
    }

    // ----------------
    // EVENT GENERATION
    // ----------------

    // define tracking variables for the while loop
    int nSaved = 0;
    unsigned long long nTried = 0;

    // set a cap on generated events, if the cross-section for events with jets is too low
    const unsigned long long maxTried = 20000000000ULL;

    // EVENT LOOP: iterate until we have generated the desired number of events (nEvents) or until the cap on the number of generated events is reached (maxTried)
    while (nSaved < nEvents && nTried < maxTried) {
        nTried++;

        // generate an event (if the generation fails, skip the iteration and proceed with another event)
        if (!pythia.next()) continue;

        // clear the vectors for each event
        pT.clear(); 
        eta.clear(); 
        phi.clear(); 
        mass.clear();
        pdg_id.clear();
        
        particles.clear();

        // prepare a variable for the total event pT
        double total_pT = 0.0;

        // PARTICLE LOOP with a fast check: compute the total event pT --> if its < jet_pT_min, skip the event
        for (const auto& particle : pythia.event) {
            
            // select only final state charged particles in midrapidity with pT > 0.2 GeV (typical for STAR)
            if (particle.isFinal() && particle.isCharged() && particle.pT() > 0.2 && std::abs(particle.eta()) < eta_acceptance) {
                double particle_pT = particle.pT();

                // pT sum
                total_pT += particle_pT;

                // fill the vectors with respective data
                pT.push_back(static_cast<float>(particle_pT));
                eta.push_back(static_cast<float>(particle.eta()));
                phi.push_back(static_cast<float>(particle.phi()));
                mass.push_back(static_cast<float>(particle.m()));
                pdg_id.push_back(particle.id());

                particles.emplace_back(particle.px(), particle.py(), particle.pz(), particle.e()); // provide particle info to FastJet
            }
        }

        // skip an empty event OR if the total event pT is lower than the minimal jet pT (we physically cannot have any jets)
        if (particles.empty() || total_pT < jet_pT_min) continue;

        // RECONSTRUCT JETS AND CORRECT THEIR pT
        // define a variable which stores whether there is a jet in an event or not (default)
        bool has_jet = false;

        // loop over various jet radii
        for (int iRadius = 0; iRadius < nRadii; iRadius++) {
            JetsEvent& jets_now = jets_by_radius[iRadius];

            // clear the vectors for each jet definition
            jets_now.clear();
            
            // JET RECONSTRUCTION
            // run fast clustering without ghosts to see if any jet exists for the given radius & skip the radius if no jet is found
            ClusterSequence fast_cs(particles, jet_defs[iRadius]);
            auto fast_jets = jet_selectors[iRadius](fast_cs.inclusive_jets(jet_pT_min));
            if (fast_jets.empty()) continue;

            // run full clustering with ghosts
            ClusterSequenceArea cs_area(particles, jet_defs[iRadius], area_def);
            
            // extract jets with |jet_eta| < jet_eta_max and jet_pT > jet_pT_min (GeV)
            auto jets = sorted_by_pt(jet_selectors[iRadius](cs_area.inclusive_jets(jet_pT_min)));

            // skip the current jet definition if we do not have any jets
            if (jets.empty()) continue;
            
            has_jet = true;

            // pT CORRECTION: AREA-BASED (AB) METHOD
            // estimate background density (GeV/area)
            auto& bkg_estimator = bkg_estimators[iRadius];
            bkg_estimator.set_particles(particles);
            double bkg_density = bkg_estimator.rho(); // runs kT clustering, applies bkg_selector, computes jet_pT/jet_area for each kT jet, and returns the median of those values

            // prevent memory reallocations: the 'reserve' method defines how much memory should the computer reserve for this vector --> the computer doesn't have to repeatedly create new buffers with larger memory allocation while calling .push_back()
            int nJets = jets.size();
            jets_now.reserve(nJets);

            // jet loop
            for (const auto& jet : jets) {

                // subtract the background
                double jet_area = jet.area();
                double jet_pT_raw = jet.pt();
                double jet_pT_corr = jet_pT_raw - bkg_density * jet_area;
            
                // fill the vectors with respective data
                jets_now.jet_pT_raw.push_back(static_cast<float>(jet_pT_raw));
                jets_now.jet_pT_corr.push_back(static_cast<float>(jet_pT_corr));
                jets_now.jet_eta.push_back(static_cast<float>(jet.eta()));
                jets_now.jet_phi.push_back(static_cast<float>(jet.phi_std()));
                jets_now.jet_mass.push_back(static_cast<float>(jet.m()));
            }
        }

        // skip the event if it doesn't contain a single jet
        if (!has_jet) continue;

        // save the event pT_hat
        pT_hat = static_cast<float>(pythia.info.pTHat());

        // store the event in the tree
        tree -> Fill();

        // store the event ID
        event_id++;

        nSaved++;
    }

    // -------------------------------------
    // SAVE RUN-LEVEL CROSS-SECTION METADATA
    // -------------------------------------

    // ensure that the metadata tree is attached to the current TFile
    file -> cd();

    // create the metadata tree
    TTree* run_info = new TTree("run_info", "PYTHIA8 run-level cross-section metadata");

    // extract the metadata and create branches
    double sigma_gen = pythia.info.sigmaGen(); // total generated cross section in mb
    double sigma_err = pythia.info.sigmaErr(); // statistical uncertainty on sigma_gen in mb
    unsigned long long nAccepted = static_cast<unsigned long long>(pythia.info.nAccepted()); // total generated events

    run_info -> Branch("sigma_gen", &sigma_gen);
    run_info -> Branch("sigma_err", &sigma_err);
    run_info -> Branch("nAccepted", &nAccepted);
    run_info -> Branch("pT_hat_min", &pT_hat_min);
    run_info -> Branch("pT_hat_max", &pT_hat_max);
    run_info -> Branch("seed", &seed);

    run_info -> Fill();

    // --------------
    // WRITE AND SAVE
    // --------------

    file -> Write();
    file -> Close();
    delete file;
}