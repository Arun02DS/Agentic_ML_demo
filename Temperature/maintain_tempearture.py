from collections import deque

class TemperatureLogger:
    def __init__(self):
        self.readings = []
        self.prefix = [0]      
        self.max_window = {}    
        self.deques = {}        

    def addReading(self, temp: int):
        self.readings.append(temp)
        self.prefix.append(self.prefix[-1] + temp)
        n = len(self.readings)

        for k in self.max_window.keys():
            if k not in self.deques:
                self.deques[k] = deque()
            dq = self.deques[k]

           
            while dq and dq[0] <= n - k - 1:
                dq.popleft()
            
           
            while dq and self.prefix[dq[-1]] <= self.prefix[n-1]:
                dq.pop()
            
            dq.append(n-1)
           
            window_sum = self.prefix[n] - self.prefix[n-k]
            self.max_window[k] = max(self.max_window[k], window_sum)

    def getAverage(self, k: int) -> float:
        n = len(self.readings)
        if k > n:
            raise ValueError("Not enough readings")
        window_sum = self.prefix[-1] - self.prefix[-1-k]
        return window_sum / k

    def getMaxWindow(self, k: int) -> float:
        n = len(self.readings)
        if k > n:
            raise ValueError("Not enough readings")
      
        if k not in self.max_window:
            max_sum = float("-inf")
            for i in range(k, n+1):
                window_sum = self.prefix[i] - self.prefix[i-k]
                max_sum = max(max_sum, window_sum)
            self.max_window[k] = max_sum
        return self.max_window[k] / k

if __name__ == "__main__":
   
    logger = TemperatureLogger()

    logger.addReading(2)
    logger.addReading(3)
    logger.addReading(-1)
    logger.addReading(5)
    logger.addReading(-2)
    logger.addReading(4)

    print("Average of last 3 readings:", logger.getAverage(3))

    print("Average of last 5 readings:", logger.getAverage(5))  
  
    print("Max average of window size 2:", logger.getMaxWindow(2))  

    print("Max average of window size 3:", logger.getMaxWindow(3))  

    logger.addReading(6)

    print("Average of last 3 readings:", logger.getAverage(3))  

    print("Max average of window size 3:", logger.getMaxWindow(3))  


    
