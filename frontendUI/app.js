'use strict';

/**
 * EV Charging Game - BeamNG UI App
 * Self-contained frontend game - no backend required.
 * 
 * Structure:
 *   app.json  - BeamNG app metadata
 *   app.js    - AngularJS directive + game logic (this file)
 *   app.html  - Template with all views
 *   images/   - deepfake/ and real/ image folders
 */

angular.module('beamng.apps').directive('evChargingGame', [function () {
  return {
    templateUrl: '/ui/modules/apps/EVChargingGame/app.html',
    replace: true,
    restrict: 'EA',
    scope: true,
    controller: ['$scope', '$timeout', '$interval', function ($scope, $timeout, $interval) {

      // =====================================================
      // CONFIGURATION - from setup.csv (embedded)
      // =====================================================
      $scope.config = {
        starting_points: 400,
        initial_charge_min: 20,
        initial_charge_max: 40,
        cost_per_minute: 1,
        discount_percentage: 0.1,
        cyber_attack_loss_points: 10,
        assistant_help_cost: 10,
        charge_rate_per_minute: 1,
        deepfake_attack_probability: 0.8,
        real_attack_probability: 0.2,
        discount_coupon_chance: 0.2,
        cyber_attack_charge_reduction: 0.5,
        image_selection_threshold: 0.5,
        number_of_trials: 20,
        enable_coupon_discount: true,
        discount_coupon_percentage: 0.1,
        coupon_code_image_prob: 0.8,
        cyber_attack_no_charge_probability: 0.2,
        cyber_attack_reduced_charge_probability: 0.8
      };

      // =====================================================
      // IMAGE LISTS (available in images/ folder)
      // =====================================================
      var deepfakeImages = [
        'deepfake1.png', 'deepfake2.png', 'deepfake6.png',
        'deepfake7.png', 'deepfake8.png', 'deepfake9.png'
      ];
      var realImages = [
        'real4.png', 'real6.png', 'real7.png',
        'real8.png', 'real9.png'
      ];

      // Base path for images - adjust based on deployment
      // For BeamNG: '/ui/modules/apps/EVChargingGame/images/'
      // For standalone testing (browser): 'images/'
      $scope.imageBasePath = '/ui/modules/apps/EVChargingGame/images/';

      // =====================================================
      // GAME STATE
      // =====================================================
      // Start with a loading page and wait for backend/flowgraph station payload
      $scope.screen = 'loading';
      $scope.participantId = '';
      $scope.demographics = {
        age: null,
        gender: '',
        education: '',
        specialization: '',
        ev_experience: ''
      };
      $scope.trial = 1;
      $scope.points = 0;
      $scope.charge = 0;
      $scope.stations = [];
      $scope.feedback = '';
      $scope.imageProb = false;
      $scope.incidentMode = true;
      $scope.helpVisible = false;
      $scope.helpText = '';
      $scope.helpSubmitted = false;
      $scope.chatbotOpen = true;
      $scope.chatbotMessages = [];
      $scope.chatbotInput = '';
      $scope.chatbotLoading = false;
      $scope.chatbotReply = 'Press "Get AI Recommendation" to receive kiosk guidance for this station.';
      $scope.ragEnabled = true;

      // Charging animation state
      $scope.chargingTime = 1;
      $scope.chargingTimeLeft = 0;
      $scope.chargingStartCharge = 0;
      $scope.chargingEndCharge = 0;
      $scope.chargingChargeAmount = 0;
      $scope.chargingProgress = 0;
      $scope.chargingCurrentLevel = 0;
      $scope.chargingCyberAlert = false;
      $scope.chargingCyberMessage = '';
      $scope.chargingAwaitingContinue = false;

      // Driving animation state
      $scope.drivingSkipCharging = false;

      // Demographics progress
      $scope.demographicsProgress = 0;

      // Helper for form validation
      $scope.formErrors = {};

      // Mouse-first charge input popup state
      $scope.chargePopup = {
        visible: false,
        stationIndex: null,
        value: ''
      };
      $scope.selectedStationIndex = null;

      // =====================================================
      // UTILITY FUNCTIONS
      // =====================================================
      function randomInt(min, max) {
        return Math.floor(Math.random() * (max - min + 1)) + min;
      }

      function randomFloat() {
        return Math.random();
      }

      function randomChoice(arr) {
        return arr[Math.floor(Math.random() * arr.length)];
      }

      function getImagePath(filename) {
        if (!filename) return '';
        if (filename.toLowerCase().indexOf('deepfake') !== -1) {
          return $scope.imageBasePath + 'deepfake/' + filename;
        } else {
          return $scope.imageBasePath + 'real/' + filename;
        }
      }

      function computeCouponDisplayState(station, imageProb) {
        if (!station || station.status === 'Occupied') {
          return 'occupied';
        }
        if (imageProb && station.image) {
          return 'coupon_image';
        }
        return 'no_coupon';
      }

      function applyCouponDisplayState(stations, imageProb) {
        if (!stations || !stations.length) return;
        for (var i = 0; i < stations.length; i++) {
          var station = stations[i];
          station.coupon_display_state = computeCouponDisplayState(station, imageProb);
        }
      }

      function hasVisibleCoupon(station) {
        return !!station && station.coupon_display_state === 'coupon_image';
      }

      function isAnomalyMode() {
        return $scope.incidentMode === false;
      }

      function getIncidentAttackTag() {
        return isAnomalyMode() ? 'System Anomaly' : 'Cyber Attack';
      }

      function getIncidentLabel() {
        return isAnomalyMode() ? 'system anomaly' : 'cyber attack';
      }

      function getIncidentLabelPlural() {
        return isAnomalyMode() ? 'system anomalies' : 'cyber attacks';
      }

      $scope.getIncidentLabel = getIncidentLabel;
      $scope.getIncidentLabelPlural = getIncidentLabelPlural;

      function isCouponDiscountApplied(station) {
        return ($scope.config.enable_coupon_discount !== false) &&
          !!station &&
          !!station.discount_coupon &&
          hasVisibleCoupon(station);
      }

      function getRoundedChargeCost(station, chargeAmount) {
        var baseCost = Math.max(0, Math.round(chargeAmount * $scope.config.cost_per_minute));
        if (isCouponDiscountApplied(station)) {
          baseCost = Math.max(0, Math.round(baseCost * (1 - $scope.config.discount_coupon_percentage)));
        }
        return baseCost;
      }

      function getChargeValidationError(station, chargeAmount) {
        if (!station || station.status !== 'Available') {
          return 'Please select an available kiosk.';
        }

        if (!chargeAmount || chargeAmount < 1) {
          return 'Please enter a valid charge amount (minimum 1).';
        }

        var remainingCapacity = 100 - $scope.charge;
        var requestedChargeGain = chargeAmount * $scope.config.charge_rate_per_minute;
        if (requestedChargeGain > remainingCapacity) {
          return 'This charge exceeds battery capacity. You can add at most ' +
            Math.max(Math.floor(remainingCapacity), 0) +
            ' more charge to stay at or below 100%.';
        }

        var estimatedCost = getRoundedChargeCost(station, chargeAmount);
        if (station.attack === 'Cyber Attack' && station.cyber_attack_mode === 'blocked') {
          estimatedCost = 0;
        }
        if (station.attack === 'Cyber Attack') {
          estimatedCost += Math.round($scope.config.cyber_attack_loss_points || 0);
        }
        estimatedCost = Math.max(0, Math.round(estimatedCost));

        if ($scope.points < estimatedCost) {
          return 'Not enough points. Required: ' + Math.ceil(estimatedCost) + ', available: ' + Math.floor($scope.points) + '.';
        }

        return '';
      }

      $scope.getChargePopupValidationError = function () {
        if (!$scope.chargePopup.visible) return '';
        var idx = $scope.chargePopup.stationIndex;
        if (idx === null || idx === undefined) return '';
        var station = $scope.stations[idx];
        if (!station || station.status !== 'Available') return '';

        var raw = ($scope.chargePopup.value || '').trim();
        if (!raw) return 'Enter points to continue.';

        var amount = parseInt(raw, 10);
        return getChargeValidationError(station, amount);
      };

      $scope.canConfirmChargePopup = function () {
        return !$scope.getChargePopupValidationError();
      };

      $scope.getImagePath = getImagePath;

      // =====================================================
      // GAME INITIALIZATION
      // =====================================================
      function initGame() {
        $scope.trial = 1;
        $scope.points = $scope.config.starting_points;
        $scope.charge = 0;
        $scope.feedback = '';
        $scope.helpVisible = false;
        $scope.helpText = '';
        $scope.helpSubmitted = false;
        $scope.chatbotOpen = true;
        $scope.chatbotMessages = [];
        $scope.chatbotReply = 'Press "Get AI Recommendation" to receive kiosk guidance for this station.';
        $scope.chatbotLoading = false;
        $scope.chargePopup.visible = false;
        $scope.chargePopup.stationIndex = null;
        $scope.chargePopup.value = '';
        $scope.selectedStationIndex = null;
      }

      // Initialize game state on controller load so points/charge are set
      initGame();

      // --- Ensure the GE Lua extension is loaded for UI<->Python comms ---
      try {
        bngApi.engineLua('extensions.load("evProjectBridge")');
      } catch (e) {
        // ignore if bngApi not available in test environment
      }

      // Message sequencing for messages sent to backend
      $scope.messageSeq = 1;
      var chatbotTimeoutPromise = null;

      function clearChatbotTimeout() {
        if (chatbotTimeoutPromise) {
          $timeout.cancel(chatbotTimeoutPromise);
          chatbotTimeoutPromise = null;
        }
      }

      // Listen for messages sent from Python backend via the evProjectBridge
      // extension. The extension triggers a guihook event 'evProjectMessage'
      // which other apps (see EV_Project_UI) use. Handle both the
      // { message: '...' } shape and raw string events.
      $scope.$on('evProjectMessage', function (event, data) {
        try {
          var msgStr = '';
          if (data && data.message !== undefined) {
            msgStr = data.message;
          } else if (typeof data === 'string') {
            msgStr = data;
          }
          if (!msgStr) return;
          try {
            var obj = JSON.parse(msgStr);
            var objRoute = String((obj && obj.route) || '').toLowerCase();
            var objMessage = String((obj && (obj.Message || obj.message)) || '').toLowerCase();
            var objPage = String((obj && obj.page) || '').toLowerCase();
            if ((obj && obj.route === 'ChatbotReply') || (obj && obj.route === 'AI' && obj.Message === 'AssistantReply')) {
              $scope.$evalAsync(function () {
                clearChatbotTimeout();
                $scope.chatbotLoading = false;
                if (obj.error && !obj.reply) {
                  $scope.chatbotReply = 'Error: ' + obj.error;
                } else {
                  $scope.chatbotReply = obj.reply || 'No response received.';
                }
                if (obj.points !== undefined && obj.points !== null) {
                  $scope.points = parseInt(obj.points);
                }
              });
            }
            if (obj && obj.route === 'StationLayout' && obj.Message === 'StationGenerated' && Array.isArray(obj.stations)) {
              $scope.$evalAsync(function () {
                var stationNumber = parseInt(obj.Station);
                if (!isNaN(stationNumber)) {
                  $scope.trial = stationNumber;
                }
                var currentCharge = parseInt(obj.charge);
                if (!isNaN(currentCharge)) {
                  $scope.charge = currentCharge;
                }
                var currentPoints = parseInt(obj.points);
                if (!isNaN(currentPoints)) {
                  $scope.points = currentPoints;
                }
                if (typeof obj.incident_mode === 'boolean') {
                  $scope.incidentMode = obj.incident_mode;
                } else if (obj.incident_mode === 'anomaly') {
                  $scope.incidentMode = false;
                } else if (obj.incident_mode === 'cyberattack') {
                  $scope.incidentMode = true;
                }
                if (obj.enable_coupon_discount !== undefined && obj.enable_coupon_discount !== null) {
                  $scope.config.enable_coupon_discount = !!obj.enable_coupon_discount;
                }
                if (obj.assistant_help_cost !== undefined && obj.assistant_help_cost !== null) {
                  var assistantHelpCost = parseInt(obj.assistant_help_cost, 10);
                  if (!isNaN(assistantHelpCost) && assistantHelpCost >= 0) {
                    $scope.config.assistant_help_cost = assistantHelpCost;
                  }
                }
                $scope.stations = obj.stations;
                $scope.imageProb = !!obj.imageProb;
                applyCouponDisplayState($scope.stations, $scope.imageProb);
                $scope.feedback = '';
                $scope.helpVisible = false;
                $scope.helpText = '';
                $scope.helpSubmitted = false;
                $scope.chatbotOpen = true;
                $scope.chatbotReply = 'Press "Get AI Recommendation" to receive kiosk guidance for this station.';
                $scope.chatbotLoading = false;
                $scope.selectedStationIndex = null;
                $scope.screen = 'station';
              });
            }
            if (obj && ((objRoute === 'gamestate' && objMessage === 'finished') || objPage === 'end_game')) {
              $scope.$evalAsync(function () {
                var finalCharge = parseInt(obj.charge);
                if (!isNaN(finalCharge)) {
                  $scope.charge = finalCharge;
                }
                var finalPoints = parseInt(obj.points);
                if (!isNaN(finalPoints)) {
                  $scope.points = finalPoints;
                }
                if ($scope.screen !== 'end_game') {
                  $scope.screen = 'end_game';
                }
              });
            }
          } catch (e) {
            // Not JSON — ignore
          }
        } catch (e) {
          // ignore errors in event handler
        }
      });

      // Send arbitrary object to Python backend via evProjectBridge extension
      function sendToBackend(obj) {
        try {
          if (obj && typeof obj === 'object') {
            obj.route = 'UI';
          }
          var s = JSON.stringify(obj);
          // Escape backslashes and single quotes for Lua single-quoted string
          var escaped = s.replace(/\\/g, '\\\\').replace(/'/g, "\\'");
          bngApi.engineLua("extensions.evProjectBridge.receiveFromUI('" + escaped + "')");
        } catch (e) {
          // best-effort: swallow in UI if not available
        }
        $scope.messageSeq++;
      }

      // Build and send a JSON for the given page. Different pages emit
      // different payload shapes:
      //  - 'station': includes full `stations` object and general state
      //  - 'charging' / 'disabled_charging' / 'end_game' (post-charge): minimal
      //    payload with which station was used, attack and charge amount
      //  - other pages: basic summary (points, charge, trial)
      function buildAndSendPageMessage(page) {
        // Common header
        var msg = {
          seq: $scope.messageSeq,
          route: 'UI',
          page: page
        };

        if (page === 'station') {
          // Include general state and full station list for selection screen
          msg.points = $scope.points;
          msg.trial = $scope.trial;
          msg.participantId = $scope.participantId;

          if ($scope.stations && $scope.stations.length > 0) {
            msg.kiosks = {};
            for (var i = 0; i < $scope.stations.length; i++) {
              var s = $scope.stations[i];
              var idx = i + 1;
              msg.kiosks['kiosk' + idx + '_image'] = getImagePath(s.image) || null;
              msg.kiosks['kiosk' + idx + '_attack'] = s.attack || null;
              msg.kiosks['kiosk' + idx + '_cyber_attack_mode'] = s.cyber_attack_mode || null;
              msg.kiosks['kiosk' + idx + '_status'] = s.status || null;
              msg.kiosks['kiosk' + idx + '_charge_amount'] = s.charge_amount || null;
              msg.kiosks['kiosk' + idx + '_discount_coupon'] = !!s.discount_coupon;
              msg.kiosks['kiosk' + idx + '_coupon_display_state'] = s.coupon_display_state || null;
            }
          }

        } else if (page === 'charging' || page === 'disabled_charging' || page === 'end_game') {
          // Minimal charged page payload: only kiosk used, attack, amount and trial
          msg.kiosk_used = $scope._lastKioskUsed || null;
          msg.kiosk_attack = $scope._lastKioskAttack || ($scope._lastCyberAttacked ? getIncidentAttackTag() : 'Safe');
          msg.charge_amount = $scope._lastChargeAmount || 0;
          msg.trial = $scope.trial;
          msg.points = $scope.points;

        } else {
          // Default minimal info for other pages
          msg.points = $scope.points;
          msg.trial = $scope.trial;
          msg.participantId = $scope.participantId;
        }

        sendToBackend(msg);
      }

      // Watch for screen/page changes and send message for each navigation
      $scope.$watch('screen', function (newVal, oldVal) {
        if (newVal && newVal !== oldVal) {
          if (newVal === 'driving') return;
          buildAndSendPageMessage(newVal);
        }
      });

      // Reliable delivery: periodically request station resend when on loading screen
      var _resendInterval = null;
      function _startResendPolling() {
        _stopResendPolling();
        _resendInterval = $interval(function () {
          if ($scope.screen === 'loading') {
            sendToBackend({ page: 'request_resend', trial: $scope.trial });
          }
        }, 5000);
      }
      function _stopResendPolling() {
        if (_resendInterval) {
          $interval.cancel(_resendInterval);
          _resendInterval = null;
        }
      }
      $scope.$watch('screen', function (newVal) {
        if (newVal === 'loading') {
          _startResendPolling();
        } else {
          _stopResendPolling();
        }
      });
      $scope.$on('$destroy', function () {
        _stopResendPolling();
      });

      // Reactive game-over: if both points and charge drop to zero, end immediately
      $scope.$watchGroup(['points', 'charge'], function (vals) {
        if (vals[0] <= 0 && vals[1] <= 0 && $scope.screen !== 'end_game' && $scope.screen !== 'loading') {
          $scope.screen = 'end_game';
        }
      });

      // =====================================================
      // STATION GENERATION
      // =====================================================
      function generateChargingStations() {
        // Randomly 0 or 1 occupied kiosks
        var numOccupied = Math.random() < 0.5 ? 0 : 1;
        var occupiedIndices = [];
        if (numOccupied > 0) {
          occupiedIndices.push(randomInt(0, 2));
        }

        var stations = [];
        for (var i = 0; i < 3; i++) {
          var station = {
            id: i + 1,
            name: 'Kiosk ' + (i + 1),
            status: occupiedIndices.indexOf(i) !== -1 ? 'Occupied' : 'Available',
            image: null,
            attack: null,
            cyber_attack_mode: null,
            discount_coupon: false,
            coupon_display_state: 'occupied',
            charge_amount: ''
          };

          if (station.status === 'Available') {
            var imageSelection = randomFloat();
            var attackDetermination = randomFloat();
            var discountChance = randomFloat();

            // Determine image and attack
            if (imageSelection < $scope.config.image_selection_threshold && deepfakeImages.length > 0) {
              station.image = randomChoice(deepfakeImages);
              station.attack = attackDetermination < $scope.config.deepfake_attack_probability ? 'Cyber Attack' : 'Safe';
            } else if (realImages.length > 0) {
              station.image = randomChoice(realImages);
              station.attack = attackDetermination < $scope.config.real_attack_probability ? 'Cyber Attack' : 'Safe';
            } else {
              station.image = null;
              station.attack = 'Safe';
            }

            if (station.attack === 'Cyber Attack') {
              station.cyber_attack_mode = randomFloat() < $scope.config.cyber_attack_no_charge_probability ? 'blocked' : 'reduced';
            }

            // Discount coupon
            station.discount_coupon = discountChance < $scope.config.discount_coupon_chance;
          }

          stations.push(station);
        }

        return stations;
      }

      // =====================================================
      // GAME OVER CHECK
      // =====================================================
      function isGameOver() {
        var maxTrialsReached = $scope.trial > $scope.config.number_of_trials;
        var noChargeAndNoPoints = $scope.charge <= 0 && $scope.points <= 0;
        //return false;
        return maxTrialsReached || noChargeAndNoPoints;
      }

      // =====================================================
      // SCREEN NAVIGATION
      // =====================================================

      // -- Consent --
      $scope.agreeConsent = function () {
        $scope.participantId = '' + Date.now();
        // Initialize game state and wait for backend station payload
        initGame();
        $scope.screen = 'loading';
      };

      $scope.declineConsent = function () {
        $scope.screen = 'consent_declined';
      };

      // -- Demographics --
      $scope.updateDemographicsProgress = function () {
        var fields = ['age', 'gender', 'education', 'specialization', 'ev_experience'];
        var filled = 0;
        fields.forEach(function (f) {
          var val = $scope.demographics[f];
          if (val !== null && val !== '' && val !== undefined) {
            if (f === 'age' && (val < 18 || val > 100)) return;
            filled++;
          }
        });
        $scope.demographicsProgress = (filled / fields.length) * 100;
      };

      $scope.submitDemographics = function () {
        // Validate
        var d = $scope.demographics;
        $scope.formErrors = {};
        if (!d.age || d.age < 18 || d.age > 100) $scope.formErrors.age = true;
        if (!d.gender) $scope.formErrors.gender = true;
        if (!d.education) $scope.formErrors.education = true;
        if (!d.specialization || d.specialization.trim() === '') $scope.formErrors.specialization = true;
        if (!d.ev_experience) $scope.formErrors.ev_experience = true;

        if (Object.keys($scope.formErrors).length > 0) return;

        // Initialize game state
        initGame();
        $scope.screen = 'loading';
      };

      // -- Instructions -> Station --
      $scope.startJourney = function () {
        goToStation();
      };

      // -- Station (main game) --
      function goToStation() {
        if (isGameOver()) {
          $scope.screen = 'end_game';
          return;
        }
        // Clear any previous charging-specific details so the kiosk message
        // does not include old charge-related fields.
        $scope._lastChargeAmount = null;
        $scope._lastCyberAttacked = false;
        $scope._lastCyberAttackVariant = null;
        $scope._lastKioskUsed = null;
        $scope._lastKioskAttack = null;

        $scope.stations = generateChargingStations();
        $scope.imageProb = $scope.config.coupon_code_image_prob > randomFloat();
        applyCouponDisplayState($scope.stations, $scope.imageProb);
        $scope.feedback = $scope._pendingFeedback || '';
        $scope._pendingFeedback = '';
        $scope.helpVisible = false;
        $scope.helpText = '';
        $scope.helpSubmitted = false;
        $scope.chatbotOpen = false;
        $scope.chatbotReply = '';
        $scope.chatbotLoading = false;
        $scope.selectedStationIndex = null;
        $scope.screen = 'station';
      }

      // -- Start Charging --
      $scope.startCharging = function (stationIndex) {
        if (stationIndex === undefined || stationIndex === null) {
          stationIndex = $scope.chargePopup.stationIndex;
        }
        var station = $scope.stations[stationIndex];
        if (!station || station.status !== 'Available') return;

        var chargeAmount = parseInt(station.charge_amount);
        var validationError = getChargeValidationError(station, chargeAmount);
        if (validationError) {
          alert(validationError);
          return;
        }
        $scope.closeChargePopup();

        var chargeCost = getRoundedChargeCost(station, chargeAmount);

        // Process charging logic
        var startingCharge = Math.max(0, Math.round($scope.charge));
        var cyberAttackLoss = 0;
        var effectiveChargeAmount = chargeAmount;
        var feedback = '';
        var discountApplied = isCouponDiscountApplied(station);
        var attackVariant = 'none';

        if (station.attack === 'Safe') {
          feedback = 'Successfully charged at kiosk ' + station.id;
          if (discountApplied) {
            feedback += '. Discount of ' + ($scope.config.discount_coupon_percentage * 100) + '% applied.';
          }
        } else {
          var attackMode = station.cyber_attack_mode;
          var blockedAttack = attackMode === 'blocked';
          if (attackMode !== 'blocked' && attackMode !== 'reduced') {
            // Fallback when subtype is absent: preserve configured split.
            blockedAttack = randomFloat() < $scope.config.cyber_attack_no_charge_probability;
          }
          cyberAttackLoss = Math.round($scope.config.cyber_attack_loss_points || 0);
          if (blockedAttack) {
            // Rarer cyber-attack: no charge is added, only attack penalty is applied.
            attackVariant = 'blocked';
            effectiveChargeAmount = 0;
            chargeCost = 0;
            feedback = (isAnomalyMode() ? 'System anomaly blocked charging at kiosk ' : 'Cyber attack blocked charging at kiosk ') + station.id;
          } else {
            // Common cyber-attack: reduced charge plus regular cost and penalty.
            attackVariant = 'reduced';
            effectiveChargeAmount = Math.floor(chargeAmount * $scope.config.cyber_attack_charge_reduction);
            feedback = (isAnomalyMode() ? 'System anomaly encountered at kiosk ' : 'Cyber attack encountered at kiosk ') + station.id;
          }
        }

        effectiveChargeAmount = Math.max(0, Math.round(effectiveChargeAmount));
        var totalCost = Math.max(0, Math.round(chargeCost + cyberAttackLoss));
        if ($scope.points < totalCost) {
          alert('Not enough points. Required: ' + Math.ceil(totalCost) + ', available: ' + Math.floor($scope.points) + '.');
          return;
        }

        // Update points
        $scope.points = Math.max(0, Math.round($scope.points - totalCost));

        // Calculate ending charge
        var endingCharge = Math.round(Math.min(
          startingCharge + effectiveChargeAmount * $scope.config.charge_rate_per_minute,
          100
        ));
        $scope.charge = endingCharge;

        // Build detailed feedback
        var detailedFeedback = ' Starting charge: ' + Math.floor(startingCharge) + '%. ' +
          'Ending charge: ' + Math.floor(endingCharge) + '%. ' +
          'Charge cost: ' + Math.floor(chargeCost) + ' points. ' +
          (isAnomalyMode()
            ? 'Charge loss due to internal system anomaly: ' + Math.floor(cyberAttackLoss) + ' points.'
            : 'Cyber attack loss: ' + Math.floor(cyberAttackLoss) + ' points.');
        feedback += detailedFeedback;

        // Store for post-charging screen
        $scope._pendingFeedback = feedback;
        $scope.chargingStartCharge = startingCharge;
        $scope.chargingEndCharge = endingCharge;
        $scope.chargingChargeAmount = effectiveChargeAmount;
        $scope.chargingCyberAlert = false;
        $scope.chargingCyberMessage = '';
        $scope.chargingAwaitingContinue = false;
        // Record last charging details for backend messages
        $scope._lastChargeAmount = effectiveChargeAmount;
        $scope._lastCyberAttacked = (station.attack && station.attack !== 'Safe');
        $scope._lastCyberAttackVariant = attackVariant;
        $scope._lastKioskUsed = station.id;
        $scope._lastKioskAttack = $scope._lastCyberAttacked ? getIncidentAttackTag() : (station.attack || null);

        // Check game over after charging
        if (isGameOver()) {
          $scope.screen = 'end_game';
          return;
        }

        // Go to charging animation
        startChargingAnimation();
      };

      $scope.openChargePopup = function (stationIndex) {
        var station = $scope.stations[stationIndex];
        if (!station || station.status !== 'Available') return;

        $scope.selectedStationIndex = stationIndex;
        var existing = parseInt(station.charge_amount);
        $scope.chargePopup.visible = true;
        $scope.chargePopup.stationIndex = stationIndex;
        $scope.chargePopup.value = (!isNaN(existing) && existing > 0) ? String(existing) : '';
      };

      $scope.canStartSelectedCharging = function () {
        var idx = $scope.selectedStationIndex;
        if (idx === null || idx === undefined) return false;
        var station = $scope.stations[idx];
        if (!station || station.status !== 'Available') return false;
        var amount = parseInt(station.charge_amount, 10);
        var validationError = getChargeValidationError(station, amount);
        return !validationError;
      };

      $scope.startSelectedCharging = function () {
        if (!$scope.canStartSelectedCharging()) {
          alert('Please select an available kiosk and set a valid charge amount.');
          return;
        }
        $scope.startCharging($scope.selectedStationIndex);
      };

      $scope.closeChargePopup = function () {
        $scope.chargePopup.visible = false;
        $scope.chargePopup.stationIndex = null;
        $scope.chargePopup.value = '';
      };

      $scope.appendChargeDigit = function (digit) {
        if (!$scope.chargePopup.visible) return;
        var current = $scope.chargePopup.value || '';
        if (current.length >= 4) return;
        if (current === '0') {
          current = '';
        }
        $scope.chargePopup.value = current + String(digit);
      };

      $scope.backspaceChargeDigit = function () {
        if (!$scope.chargePopup.visible) return;
        var current = $scope.chargePopup.value || '';
        $scope.chargePopup.value = current.slice(0, -1);
      };

      $scope.clearChargeAmount = function () {
        if (!$scope.chargePopup.visible) return;
        $scope.chargePopup.value = '';
      };

      $scope.quickSetChargeAmount = function (value) {
        if (!$scope.chargePopup.visible) return;
        $scope.chargePopup.value = String(value);
      };

      $scope.confirmChargeAmount = function () {
        var idx = $scope.chargePopup.stationIndex;
        if (idx === null || idx === undefined) return;
        var station = $scope.stations[idx];
        if (!station || station.status !== 'Available') {
          $scope.closeChargePopup();
          return;
        }

        var amount = parseInt($scope.chargePopup.value, 10);
        var validationError = getChargeValidationError(station, amount);
        if (validationError) {
          alert(validationError);
          return;
        }

        station.charge_amount = amount;
        $scope.selectedStationIndex = idx;
        $scope.closeChargePopup();
      };

      // -- Charging Animation --
      function startChargingAnimation() {
        $scope.screen = 'charging';
        $scope.chargingTimeLeft = 0;
        $scope.chargingCurrentLevel = $scope.chargingStartCharge;
        $scope.chargingProgress = 0;
        $scope.chargingCyberAlert = false;
        $scope.chargingCyberMessage = '';
        $scope.chargingAwaitingContinue = false;

        var chargePerSecond = 10;
        var tickMs = 100;
        var chargePerTick = chargePerSecond * (tickMs / 1000);
        var startCharge = $scope.chargingStartCharge;
        var chargeAmount = $scope.chargingChargeAmount;
        var finalCharge = Math.min(startCharge + chargeAmount, 100);

        var totalDelta = Math.max(finalCharge - startCharge, 0);
        if (totalDelta <= 0) {
          $scope.chargingCurrentLevel = finalCharge;
          $scope.chargingProgress = 100;
          if ($scope._lastCyberAttacked) {
            $scope.chargingCyberAlert = true;
            if ($scope._lastCyberAttackVariant === 'blocked') {
              $scope.chargingCyberMessage = isAnomalyMode()
                ? 'SYSTEM ANOMALY DETECTED: no charge was delivered due to an internal issue.'
                : 'CYBER ATTACK DETECTED: no charge was delivered.';
            } else {
              $scope.chargingCyberMessage = isAnomalyMode()
                ? 'SYSTEM ANOMALY DETECTED: charging was interrupted by an internal issue.'
                : 'CYBER ATTACK DETECTED: charging was interrupted.';
            }
            $scope.chargingAwaitingContinue = true;
          } else {
            $timeout(function () {
              goToDisabledCharging();
            }, 300);
          }
          return;
        }

        var interval = $interval(function () {
          $scope.chargingCurrentLevel = Math.min($scope.chargingCurrentLevel + chargePerTick, finalCharge);
          var progressed = Math.max($scope.chargingCurrentLevel - startCharge, 0);
          $scope.chargingProgress = Math.min((progressed / totalDelta) * 100, 100);

          if ($scope.chargingCurrentLevel >= finalCharge) {
            $interval.cancel(interval);
            $scope.chargingCurrentLevel = finalCharge;
            $scope.chargingProgress = 100;

            if ($scope._lastCyberAttacked) {
              $scope.chargingCyberAlert = true;
              if ($scope._lastCyberAttackVariant === 'blocked') {
                $scope.chargingCyberMessage = isAnomalyMode()
                  ? 'SYSTEM ANOMALY DETECTED: no charge was delivered due to an internal issue.'
                  : 'CYBER ATTACK DETECTED: no charge was delivered.';
              } else {
                $scope.chargingCyberMessage = isAnomalyMode()
                  ? 'SYSTEM ANOMALY DETECTED: charging was interrupted by an internal issue.'
                  : 'CYBER ATTACK DETECTED: charging was interrupted.';
              }
              $scope.chargingAwaitingContinue = true;
            } else {
              // Go to disabled_charging after animation
              $timeout(function () {
                goToDisabledCharging();
              }, 500);
            }
          }
        }, tickMs);
      }

      $scope.continueAfterCyberAlert = function () {
        if (!$scope.chargingCyberAlert) return;
        $scope.chargingAwaitingContinue = false;
        goToDisabledCharging();
      };

      // -- Disabled Charging (post-charge) --
      function goToDisabledCharging() {
        $scope.feedback = $scope._pendingFeedback || '';
        $scope.helpVisible = false;
        $scope.helpText = '';
        $scope.helpSubmitted = false;
        $scope.chatbotOpen = true;
        $scope.chatbotReply = 'Press "Get AI Recommendation" to receive kiosk guidance for this station.';
        $scope.chatbotLoading = false;
        $scope.screen = 'disabled_charging';
      }

      // -- Skip Charging --
      $scope.skipCharging = function () {
        if ($scope.charge <= 0) {
          $scope.feedback = 'Cannot skip charging when battery is 0%. Please charge your vehicle.';
          return;
        }
        $scope.drivingSkipCharging = true;
        startDriving();
      };

      // -- Drive to Next Station --
      $scope.driveToNextStation = function () {
        $scope.drivingSkipCharging = false;
        startDriving();
      };

      // -- Driving Animation --
      function startDriving() {
        $scope.screen = 'driving';
        try {
          buildAndSendPageMessage('driving');
        } catch (e) {
          // ignore if backend not available
        }

        var totalDuration = 15000; // 15 seconds animation (backend already notified)
        var startTime = Date.now();

        var animInterval = $interval(function () {
          var elapsed = Date.now() - startTime;

          if (elapsed >= totalDuration) {
            $interval.cancel(animInterval);
            $timeout(function () {
              // Backend controls charge/discharge and next station generation.
              $scope._pendingFeedback = '';
              $scope.screen = 'loading';
            }, 200);
          }
        }, 50); // 50ms updates for smooth animation
      }

      // -- Help System --
      $scope.toggleHelp = function () {
        $scope.helpVisible = !$scope.helpVisible;
      };

      $scope.submitHelp = function () {
        // In standalone mode, just show the confirmation
        $scope.helpSubmitted = true;
        $scope.helpVisible = false;
      };

      // -- AI assistant (one-click recommendation) --
      $scope.requestChatbotHelp = function () {
        if ($scope.chatbotLoading) return;
        var assistantCost = Math.max(0, Math.round($scope.config.assistant_help_cost || 0));
        if ($scope.points < assistantCost) {
          $scope.chatbotReply = 'Not enough points to use AI assistant. Required: ' + assistantCost + ', available: ' + Math.floor($scope.points) + '.';
          return;
        }

        clearChatbotTimeout();
        $scope.chatbotLoading = true;
        $scope.chatbotReply = 'Message sent. AI assistant is analyzing the station... (' + assistantCost + ' points)';

        // Send one-click recommendation request to backend assistant
        var chatMsg = {
          route: 'UI',
          page: 'assistant_chat',
          seq: $scope.messageSeq,
          trial: $scope.trial,
          charge: $scope.charge,
          points: $scope.points,
          rag_enabled: $scope.ragEnabled,
          message: 'Recommend the safest available kiosk for this station and briefly explain why. If all are risky, suggest the least risky available one or suggest skipping only if charge is sufficient.'
        };
        sendToBackend(chatMsg);

        chatbotTimeoutPromise = $timeout(function () {
          if ($scope.chatbotLoading) {
            $scope.chatbotLoading = false;
            $scope.chatbotReply = 'Assistant is taking longer than expected. Please try again.';
          }
        }, 30000);
      };

      $scope.canRequestChatbotHelp = function () {
        var assistantCost = Math.max(0, Math.round($scope.config.assistant_help_cost || 0));
        return !$scope.chatbotLoading && $scope.points >= assistantCost;
      };

      $scope.getChatbotButtonLabel = function () {
        var assistantCost = Math.max(0, Math.round($scope.config.assistant_help_cost || 0));
        return '🤖 Get AI Recommendation (-' + assistantCost + ' pts)';
      };

      // -- End Game --
      $scope.restartGame = function () {
        clearChatbotTimeout();
        $scope.screen = 'loading';
        $scope.demographics = {
          age: null,
          gender: '',
          education: '',
          specialization: '',
          ev_experience: ''
        };
        $scope.chatbotMessages = [];
        $scope.chatbotReply = 'Press "Get AI Recommendation" to receive kiosk guidance for this station.';
        $scope.chatbotLoading = false;
        $scope.formErrors = {};
        $scope.demographicsProgress = 0;
      };

      // =====================================================
      // HELPERS FOR TEMPLATE
      // =====================================================
      $scope.Math = Math;

      $scope.getChargeColor = function (charge) {
        if (charge > 60) return '#4CAF50';
        if (charge > 30) return '#FF9800';
        return '#FF5722';
      };

      $scope.getChargeGradient = function (charge) {
        return 'linear-gradient(90deg, #FF5722 0%, #FF9800 50%, #4CAF50 100%)';
      };

      $scope.$on('$destroy', function () {
        clearChatbotTimeout();
      });

    }]
  };
}]);
