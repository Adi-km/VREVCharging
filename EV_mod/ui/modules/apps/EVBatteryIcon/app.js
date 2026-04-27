angular.module('beamng.apps').directive('evBatteryIcon', [function () {
  return {
    templateUrl: '/ui/modules/apps/EVBatteryIcon/app.html',
    replace: true,
    restrict: 'EA',
    scope: true,
    controller: ['$scope', function ($scope) {
      $scope.charge = 0;
      $scope.odometer = 0;

      $scope.getBatteryColor = function () {
        if ($scope.charge > 60) return '#3ed46c';
        if ($scope.charge > 30) return '#f3b63f';
        return '#ef5350';
      };

      try {
        bngApi.engineLua('extensions.load("evProjectBridge")');
      } catch (e) {
        // ignore when not running inside BeamNG UI
      }

      $scope.$on('evBatteryMessage', function (event, data) {
        try {
          var msgStr = '';
          if (data && data.message !== undefined) {
            msgStr = data.message;
          } else if (typeof data === 'string') {
            msgStr = data;
          }
          if (!msgStr) return;

          var obj = JSON.parse(msgStr);
          if (!obj || obj.route !== 'Battery' || obj.Message !== 'ChargeUpdate') return;

          $scope.$evalAsync(function () {
            var c = parseFloat(obj.charge);
            if (!isNaN(c)) {
              if (c < 0) c = 0;
              if (c > 100) c = 100;
              $scope.charge = c;
            }

            var d = parseFloat(obj.odometer);
            if (!isNaN(d)) {
              $scope.odometer = d;
            }
          });
        } catch (e) {
          // ignore malformed payload
        }
      });
    }]
  };
}]);
