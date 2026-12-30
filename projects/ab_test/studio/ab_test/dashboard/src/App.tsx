/// <reference path="./marimo-studio.d.ts" />

import * as Tabs from "@radix-ui/react-tabs";

import { useTheme } from "./lib/use-theme.ts";
import { Colophon } from "./components/Colophon.tsx";
import { Cuped } from "./components/Cuped.tsx";
import { FairSplit } from "./components/FairSplit.tsx";
import { FalseWinRates } from "./components/FalseWinRates.tsx";
import { Hero } from "./components/Hero.tsx";
import { NotebookProvider } from "./components/Inspector.tsx";
import { Method } from "./components/Method.tsx";
import { NotebookMap } from "./components/NotebookMap.tsx";
import { PeekingLab } from "./components/PeekingLab.tsx";
import { RealTestChart } from "./components/RealTestChart.tsx";
import { ResultsGrid } from "./components/ResultsGrid.tsx";
import { StarSchema } from "./components/StarSchema.tsx";
import { TopBar } from "./components/TopBar.tsx";

const SECTIONS = [
  { id: "peeking", label: "Peeking" },
  { id: "model", label: "How the data is modelled" },
  { id: "notebook", label: "Inside the notebook" },
  { id: "cuped", label: "CUPED" },
];

export const App = () => {
  const { palette, scheme, toggle } = useTheme();

  return (
    <NotebookProvider>
      <a className="skip" href="#main">Skip to content</a>
      <TopBar onToggleScheme={toggle} scheme={scheme} />

      <div className="shell" id="main">
        <Hero palette={palette} />

        <div className="band">
          <ResultsGrid />
        </div>

        <Tabs.Root className="tabs" defaultValue="peeking">
          <Tabs.List className="tabs__list" aria-label="Sections">
            {SECTIONS.map((section) => (
              <Tabs.Trigger
                className="tabs__trigger"
                key={section.id}
                value={section.id}
              >
                {section.label}
              </Tabs.Trigger>
            ))}
          </Tabs.List>

          <Tabs.Content className="tabs__content" value="peeking">
            <div className="panel-block">
              <div className="panel-block__head">
                <div>
                  <h2 className="panel-block__title">
                    Checking early turns noise into false winners
                  </h2>
                  <p className="panel-block__note">
                    Run a test where both groups were treated the same. Any win
                    it reports is a false one.
                  </p>
                </div>
              </div>
              <PeekingLab palette={palette} />
            </div>

            <div className="split">
              <div className="panel-block">
                <h2 className="panel-block__title">
                  What all the simulated tests say
                </h2>
                <FalseWinRates palette={palette} />
              </div>
              <div className="panel-block">
                <h2 className="panel-block__title">
                  The real men&rsquo;s email test, look by look
                </h2>
                <RealTestChart palette={palette} />
              </div>
            </div>

            <Method>
              <p>
                The simulation takes the customers who received no email, splits
                them into two groups by coin flip, and scores the difference in
                visit rate after each tenth of the data arrives. Because both
                groups got the same treatment, every &ldquo;win&rdquo; is noise.
              </p>
              <p>
                Scoring once at the end with <code>|z| &gt; 1.96</code>{" "}
                produces false winners about 5% of the time, as designed.
                Scoring after each batch and stopping at the first crossing
                produces them far more often, because each look is another
                chance to cross. The fix spends the same 5% across all ten looks
                with a falling boundary,{" "}
                <code>
                  c<sub>k</sub> = 2.087 &times; &radic;(10 / k)
                </code>, an O&rsquo;Brien&ndash;Fleming bound, which restores
                the intended rate.
              </p>
            </Method>
          </Tabs.Content>

          <Tabs.Content className="tabs__content" value="model">
            <div className="panel-block">
              <div className="panel-block__head">
                <div>
                  <h2 className="panel-block__title">
                    One row per customer, four dimensions around it
                  </h2>
                  <p className="panel-block__note">
                    A test assignment, a channel and an area type can be sliced
                    without duplicating a single customer.
                  </p>
                </div>
              </div>
              <StarSchema palette={palette} />
            </div>

            <div className="panel-block">
              <div className="panel-block__head">
                <div>
                  <h2 className="panel-block__title">The split was fair</h2>
                  <p className="panel-block__note">
                    Before trusting any difference, check that the three groups
                    started out alike in size.
                  </p>
                </div>
              </div>
              <FairSplit />
            </div>
          </Tabs.Content>

          <Tabs.Content className="tabs__content" value="notebook">
            <div className="panel-block">
              <div className="panel-block__head">
                <div>
                  <h2 className="panel-block__title">
                    Every cell, and what feeds what
                  </h2>
                  <p className="panel-block__note">
                    Read out of the notebook&rsquo;s own source. Select a cell
                    for its code and its result. Changing the audience
                    highlights the cells that depend on it.
                  </p>
                </div>
              </div>
              <NotebookMap palette={palette} />
            </div>
          </Tabs.Content>

          <Tabs.Content className="tabs__content" value="cuped">
            <div className="panel-block">
              <div className="panel-block__head">
                <div>
                  <h2 className="panel-block__title">
                    CUPED did not help here
                  </h2>
                  <p className="panel-block__note">
                    A standard variance-reduction technique, tried and found to
                    make almost no difference.
                  </p>
                </div>
              </div>
              <Cuped />
            </div>
          </Tabs.Content>
        </Tabs.Root>

        <Colophon />
      </div>
    </NotebookProvider>
  );
};
