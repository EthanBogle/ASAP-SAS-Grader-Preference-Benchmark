class Facilitator:
    def __init__(self, agent, oracle):
        self.agent = agent
        self.oracle = oracle

    def run(self):
        message = self.agent(None)
        message = self.oracle(message)
        while message is not None:
            message = self.agent(message)
            message = self.oracle(message)

# Example illustrating the interaction
if __name__ == '__main__':
    def agent(i):
        return 1 if i is None else i+1
    def oracle(i):
        return None if i == 10 else i

    experiment = Facilitator(agent, oracle)
    experiment.run()
    print('Finished sanity check')
