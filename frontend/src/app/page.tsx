import { Contents } from "@/components/Contents";
import {
  BeatsFigure,
  MethodsFigure,
  NightFigure,
  PeopleFigure,
  RatesFigure,
  ReliedOnTable,
  TestNightsTable,
} from "@/components/figures";
import { ScreeningTool } from "@/components/ScreeningTool";

const REPO = "https://github.com/meghnarav/nightwatch-ecg";

const CHAPTERS = [
  ["problem", "Problem"],
  ["aim", "Aim"],
  ["approach", "Approach"],
  ["work", "Methods"],
  ["findings", "Findings"],
  ["try", "Demonstration"],
  ["new", "Contribution"],
  ["healthcare", "Potential use in healthcare"],
  ["limits", "Limitations"],
  ["next", "Future work"],
  ["sources", "Sources"],
] as const;

export default function Page() {
  return (
    <>
      <header className="masthead">
        <div className="wrap">
          <p className="name">Nightwatch ECG</p>
          <p>Research prototype. Not for clinical use.</p>
          <a href="#try">Try the model</a>
          <a href={REPO}>Code and data</a>
        </div>
      </header>

      <div className="wrap layout">
        <Contents chapters={CHAPTERS} />

        <main>
          <section className="opening">
            <h1>Detecting sleep apnea from a single overnight ECG</h1>
            <p className="byline">
              <strong>Meghna Ravikumar</strong>, 24BAI1134
            </p>
            <p className="abstract">
              Sleep apnea is a condition in which breathing repeatedly stops or becomes shallow during sleep. Testing
              for it usually requires a night of recording with several sensors. This project examines how much can be
              detected from one of them, the electrocardiogram (ECG), which records the electrical activity of the heart
              and is already in routine clinical use.
            </p>
            <NightFigure />
          </section>

          <section aria-label="Summary">
            <h2>Summary</h2>
            <dl className="summary">
              <div>
                <dt>Model</dt>
                <dd>
                  A small neural network that analyzes the heartbeats in an overnight ECG and flags each minute likely
                  to contain apnea. It can be run on this page.
                </dd>
              </div>
              <div>
                <dt>Main result</dt>
                <dd>
                  The model achieved a mean AUC of 0.88 on participants excluded from training, and 0.91 on 35 further
                  nights. The AUC (area under the ROC curve) is the probability that the model scores a randomly chosen
                  apnea minute above a randomly chosen normal minute. Here both come from the same night. A value of 0.5
                  corresponds to chance and 1.0 to perfect ranking.
                </dd>
              </div>
              <div>
                <dt>Comparison</dt>
                <dd>
                  A single measurement of heartbeat variation, with no machine learning, achieved an AUC of 0.84. This
                  suggests that much of the useful information is in the heart rhythm itself.
                </dd>
              </div>
              <div>
                <dt>Scope</dt>
                <dd>
                  The model is a research prototype, not a medical test. It was studied on 70 nights from about 31
                  participants, which is too few to support clinical use.
                </dd>
              </div>
            </dl>
          </section>

          <section id="problem">
            <h2>Problem</h2>
            <p>
              In obstructive sleep apnea, the throat narrows or closes during sleep. Breathing becomes shallow or stops
              for ten seconds or more, blood oxygen falls, and the brain briefly rouses the body to restore breathing.
              This can occur hundreds of times a night. Most people do not remember these events and may notice only
              tiredness during the day.
            </p>
            <p>
              The condition is common. One study estimated that 936 million adults aged 30 to 69 have it worldwide,
              including 425 million with a moderate or severe form.
              <Cite n={1} /> It is also associated with heart disease. Between 40% and 80% of people with conditions such as
              high blood pressure, heart failure or stroke have sleep apnea, yet it is often not recognized in
              cardiology practice.
              <Cite n={2} />
            </p>
            <p>
              The standard test is an overnight stay in a sleep laboratory, where brain activity, breathing, oxygen,
              movement and heart activity are recorded. Simpler home tests are available and are recommended for many
              people, but they still require dedicated equipment, a separate night of recording and interpretation by a
              specialist.
              <Cite n={3} /> Testing also depends on someone first suspecting apnea, which is less likely for people who
              sleep alone.
            </p>
          </section>

          <section id="aim">
            <h2>Aim</h2>
            <p>
              The project addresses one main question:{" "}
              <strong>
                can a single overnight ECG show, minute by minute, when a sleeping person is experiencing apnea?
              </strong>
            </p>
            <p>
              A second aim was to evaluate the method under realistic conditions. Health prediction models often perform
              well in the study that introduces them and less well on new people. The evaluation was therefore designed
              to measure generalization, meaning performance on participants whose recordings were not used to train the
              model.
            </p>
          </section>

          <section id="approach">
            <h2>Approach</h2>
            <p>
              Heart rate responds to breathing. It usually slows when breathing stops and rises when breathing resumes.
              A series of apneas therefore produces a slow, repeating wave in the heart rate, a pattern known as
              cyclical variation of heart rate and described in 1984.
              <Cite n={4} />
            </p>
            <BeatsFigure />
            <p>
              The ECG also contains a second, weaker source of information. The movement of the chest during breathing
              slightly changes the strength of the electrical signal reaching the sensor, so the height of each
              heartbeat carries a trace of the breathing pattern. This is known as ECG-derived respiration.
            </p>
            <p>
              The method is based on these two effects. Rather than analyzing the complete ECG signal, it first reduces
              each
              recording to <strong>the time between heartbeats</strong>, called the RR interval, and{" "}
              <strong>the height of each beat</strong>, called the R-peak amplitude. A small
              neural network, which is a program that learns patterns from labeled examples, then examines five minutes
              at a time and scores the middle minute.
            </p>
          </section>

          <section id="work">
            <h2>Methods</h2>
            <h3>Data</h3>
            <p>
              The project uses the Apnea-ECG Database, a public collection created for research on this question.
              <Cite n={5} /> The main study used its 35 training nights. Experts had labeled every minute as containing apnea
              or not, using breathing sensors that are not available to the model. These nights contain 17,023 minutes,
              of which 6,511 are labeled as apnea.
            </p>
            <h3>Participant-level cross-validation</h3>
            <p>
              Some participants were recorded on more than one night. If a model is trained on one night from a
              participant and tested on another, it may perform well by recognizing the individual rather than the
              apnea, a problem known as data leakage. A separate check confirmed this risk. A simple classifier
              identified which of the 35 recordings a segment of raw ECG came from 88% of the time, and about half the
              time from heartbeat information alone. Recordings were therefore matched by age, sex, height and weight
              and grouped into 24 likely individuals. The models were then evaluated by six-fold cross-validation: the
              groups were divided into six sets, and each set was used once for testing while the models were trained on
              the others.
            </p>
            <p>
              The final study was preregistered, meaning that its hypotheses, outcome measures and criteria for success
              were recorded before the models were trained. The preregistration is public and has not been changed
              since. Deviations from it are listed on the project page.
            </p>
            <h3>Models tested</h3>
            <ol className="attempts">
              <li>
                <strong>Initial models.</strong> The earliest networks performed no better than chance on new participants. This
                stage also tested training without combining data from different hospitals in one place, an approach
                called federated learning, which has been set aside for now.
              </li>
              <li>
                <strong>Networks using the full ECG.</strong> Larger networks trained on the raw signal performed better than chance, but not as well as a baseline model, a simpler reference method that used predefined heartbeat measurements.
              </li>
              <li>
                <strong>A small network using heartbeats only.</strong> This is the method described above, and it gave the
                best results. It has about 2,100 parameters, the values adjusted during training, whereas many modern
                networks have millions.
              </li>
            </ol>
          </section>

          <section id="findings">
            <h2>Findings</h2>
            <h3>The small heartbeat network performed best</h3>
            <p>
              All methods were compared by within-night AUC. The AUC was calculated separately for each night with at
              least 30 apnea minutes and then averaged so that each participant had equal weight.
            </p>
            <MethodsFigure />
            <p>
              The small heartbeat network had the highest AUC, and adding the predefined measurements did not improve
              it. The networks using the full ECG had the lowest values. A likely explanation is that 35 nights are too
              few for a network to learn the relevant patterns directly from the raw signal.
            </p>
            <p>
              Measuring only how much the RR interval varies within a minute gives an AUC of 0.84, as shown in the third
              row. The network’s advantage is unlikely to be due to chance, but it is modest. This comparison was
              exploratory: it was added after the main results were known, to estimate how much the network itself
              contributes.
            </p>

            <h3>The improvement was consistent across participants</h3>
            <p>
              Because an average can conceal poor performance in some cases, results were also examined for each
              participant. The heartbeat network had a higher AUC than the baseline for all 15 participants with enough
              apnea to be assessed. Performance still varied, from nearly perfect for some participants to poor for one.
            </p>
            <PeopleFigure />

            <h3>Whole-night estimates were approximate</h3>
            <p>
              Combining the minute scores gives an estimate for the whole night, expressed as the number of minutes per
              hour that contain apnea. The mean absolute error, the average size of the difference from the expert
              value, was 10 minutes per hour. Assigning a constant average value to every night would give an error of
              19.
            </p>
            <RatesFigure />
            <p>
              The estimates were biased toward the middle of the range. They were about 8 minutes per hour too low for
              the 20 nights with clear apnea, and about 8 too high for the 10 healthy nights. As a result, a healthy
              night may appear mildly affected, and a severe case may appear milder than it is.
            </p>

            <h3>Heartbeat timing was the main source of information</h3>
            <p>An ablation study was carried out, in which parts of the model or its training data were removed or changed one at a time to measure their effect.</p>
            <ReliedOnTable />
            <p>
              RR intervals contributed most, while R-peak amplitude added almost nothing. Including the surrounding
              minutes improved the results, but nine minutes were no better than five. Training on more participants
              improved performance at first, and the benefit had nearly leveled off with the full group. All
              participants come from one small collection, so this may not hold for other populations.
            </p>

            <h3>Results were similar on 35 additional nights</h3>
            <p>
              The collection includes a further 35 nights reserved for testing. These were scored last, using the
              finished model without further training, and the scoring rules were written in advance. The one exception
              is the example night on this page, which had already been compared with the expert labels. Twelve of the
              nights come from seven participants who do not appear to be in the training nights. These provide the most
              relevant test of generalization.
            </p>
            <p>
              Two further measures are reported here. Sensitivity is the percentage of apnea minutes that the model
              detected, and specificity is the percentage of normal minutes that it correctly left unflagged.
            </p>
            <TestNightsTable />
            <p>
              The AUC for new participants was higher than in the main study. However, only five of the seven had enough
              apnea to be included in it, so the result could change noticeably with a different sample. The simple
              measurement again performed nearly as well.
            </p>
            <p>
              Among the new participants, the whole-night estimates ranked every night with clear apnea above every
              healthy night. Two of the other nights had large errors: in one, the model detected only 41 of 200 apnea
              minutes, and in another it produced 187 false positives, normal minutes flagged as apnea. The
              signal-quality warning would have appeared for both.
            </p>
            <p>
              These nights also allow a comparison with earlier work. The model’s accuracy, the percentage of all
              minutes classified correctly, was 86%. The five best entries in a 2000 competition reached between 87% and
              93% on the same nights.
              <Cite n={6} /> Competition teams could submit several times and see their scores, whereas this model was scored
              once. The model is therefore less accurate than the best existing methods on these nights.
            </p>
          </section>

          <section id="try">
            <h2>Demonstration</h2>
            <p>
              The working model is shown below with the example night from the top of the page. Each strip represents
              one hour. Taller bars indicate a higher apnea score, and the dark line beneath marks the minutes that
              experts labeled as apnea.
            </p>
            <ScreeningTool />
            <p>
              Based on age, sex, height and weight, this participant does not appear in the 35 training nights. The
              recording was the first in the test set to meet that condition, and it was selected before its results
              were compared with the expert labels. The model detected 204 of 209 apnea minutes (sensitivity 98%) and
              correctly left 223 of 260 normal minutes unflagged (specificity 86%). Performance on this night was above
              average overall. Across all 35 test nights, sensitivity was 80% and specificity was 90%.
            </p>
          </section>

          <section id="new">
            <h2>Contribution</h2>
            <p>
              Detecting apnea from an ECG is an established research topic. Teams in a public competition used this same
              collection in 2000, and many studies have followed.
              <Cite n={6} /> Some earlier methods have also been more accurate on the same nights. The contribution of this
              project lies mainly in how the method was evaluated and made available:
            </p>
            <ul className="points">
              <li>
                <strong>Participant-level evaluation.</strong> Earlier research has shown that including the same person in both training and testing makes results on this collection appear better than they are.
                <Cite n={7} /> Likely repeat participants were kept together in the main study and identified in the
                additional test.
              </li>
              <li>
                <strong>Preregistration.</strong> The hypotheses and criteria for success were fixed before the final models were trained.
              </li>
              <li>
                <strong>Comparison with a single measurement.</strong> This shows how much of the result comes from machine
                learning and how much from a heart rhythm pattern that has been known for decades.
              </li>
              <li>
                <strong>Local processing.</strong> The model is small enough to run in a web browser, so a recording can be
                analyzed without being sent elsewhere.
              </li>
              <li>
                <strong>Signal-quality warning.</strong> If heartbeats cannot be detected reliably, a warning appears above
                the result.
              </li>
              <li>
                <strong>Open reporting.</strong> Unsuccessful experiments, code and predictions are published so that the
                results can be checked.
              </li>
            </ul>
          </section>

          <section id="healthcare">
            <h2>Potential use in healthcare</h2>
            <p>
              The model is not ready for use with patients. If larger studies confirmed the results, its most realistic
              role would be as an early screening aid that helps identify who should have a full sleep test. It would
              not replace that test.
            </p>
            <h3>Cardiology</h3>
            <p>
              Many heart patients already wear a portable ECG recorder for a day and a night to check for rhythm
              problems. The same recording could be examined for signs of apnea without another night of testing. Apnea
              is common and often unrecognized in these patients. The American Heart Association recommends screening
              for it in people with high blood pressure that is difficult to control or atrial fibrillation, an
              irregular heartbeat, that returns after treatment.
              <Cite n={2} />
            </p>
            <h3>Sleep clinics</h3>
            <p>
              An approximate ranking could help clinics with waiting lists prioritize people who are likely to have
              severe apnea. Minute-by-minute results could also direct a specialist to the relevant parts of a recording
              and allow the model’s output to be checked against the signal.
            </p>
            <h3>Settings without a sleep laboratory</h3>
            <p>
              An ECG recorder is much simpler than the equipment in a sleep laboratory. A tool that needs one sensor, an
              ordinary computer and no internet connection during analysis could provide an initial check where sleep
              testing is not available.
            </p>
            <h3>Hospitals and device manufacturers</h3>
            <p>
              Because the model is small, it could potentially run on a recorder or phone. Keeping recordings on the
              device would reduce the privacy concerns involved in transferring them. The signal-quality check is also
              relevant here, since a device that reports when a recording is unsuitable is safer than one that always
              returns a result.
            </p>
          </section>

          <section id="limits">
            <h2>Limitations</h2>
            <ul className="points">
              <li>
                <strong>The model cannot diagnose or rule out apnea.</strong> Individual minutes are often misclassified, and
                healthy nights can appear mildly affected.
              </li>
              <li>
                <strong>Its output differs from the standard clinical measure.</strong> Clinics use the apnea-hypopnea index (AHI), the number of breathing events per hour of sleep. This model counts minutes that contain apnea.
              </li>
              <li>
                <strong>The training sample is small and not diverse.</strong> Of the 35 training nights, 30 are from men, and ages range
                from 27 to 63. Performance in women, older adults and children is largely unknown.
              </li>
              <li>
                <strong>Other conditions may affect the result.</strong> The model has not been tested on people with an
                irregular heartbeat, a pacemaker or medication that slows the heart. Any of these could hide or imitate
                the pattern it uses.
              </li>
              <li>
                <strong>A clear signal is required.</strong> Heartbeat detection was poor in 6 of the 35 training recordings.
              </li>
              <li>
                <strong>Analysis takes place after the recording ends.</strong> Each minute is compared with the whole night,
                so the model cannot provide a real-time alarm.
              </li>
            </ul>
          </section>

          <section id="next">
            <h2>Future work</h2>
            <ol className="attempts">
              <li>
                <strong>External validation.</strong> Testing on recordings from other hospitals is the most important next step. It would
                require hundreds of participants, including more women, a wider range of ages and people with heart
                conditions.
              </li>
              <li>
                <strong>Improving whole-night estimates.</strong> The tendency toward middle values should be corrected so that
                healthy and severe nights are estimated more accurately.
              </li>
              <li>
                <strong>Handling poor signals.</strong> This is especially relevant to watches and patches, which produce
                noisier recordings than hospital equipment.
              </li>
              <li>
                <strong>Adding a second sensor.</strong> Blood oxygen, which many watches already estimate, often falls during
                apnea and may provide information that the ECG does not.
              </li>
              <li>
                <strong>Evaluating clinical benefit.</strong> Accuracy alone does not establish clinical benefit. A clinical
                trial would be needed to determine whether it helps more people receive appropriate testing, and
                clinical use would require approval as a medical device.
              </li>
            </ol>
          </section>

          <section id="sources">
            <h2>Sources</h2>
            <ol className="sources">
              <li id="source-1">
                Benjafield et al., 2019.{" "}
                <a href="https://pubmed.ncbi.nlm.nih.gov/31300334/">
                  Estimation of the global prevalence and burden of obstructive sleep apnoea
                </a>
                . Lancet Respiratory Medicine. Funded by ResMed, which makes sleep apnea equipment.
              </li>
              <li id="source-2">
                Yeghiazarians et al., 2021.{" "}
                <a href="https://doi.org/10.1161/CIR.0000000000000988">Obstructive sleep apnea and cardiovascular disease</a>
                . A statement from the American Heart Association. Circulation.
              </li>
              <li id="source-3">
                Kapur et al., 2017.{" "}
                <a href="https://doi.org/10.5664/jcsm.6506">
                  Clinical practice guideline for diagnostic testing for adult obstructive sleep apnea
                </a>
                . Journal of Clinical Sleep Medicine.
              </li>
              <li id="source-4">
                Guilleminault et al., 1984.{" "}
                <a href="https://doi.org/10.1016/s0140-6736(84)90062-x">
                  Cyclical variation of the heart rate in sleep apnoea syndrome
                </a>
                . Lancet.
              </li>
              <li id="source-5">
                Penzel et al., 2000. <a href="https://physionet.org/content/apnea-ecg/1.0.0/">Apnea-ECG Database</a>,
                PhysioNet. Shared under the{" "}
                <a href="https://opendatacommons.org/licenses/by/1-0/">Open Data Commons Attribution License</a>.
              </li>
              <li id="source-6">
                PhysioNet and Computers in Cardiology, 2000.{" "}
                <a href="https://physionet.org/content/challenge-2000/1.0.0/">Challenge results</a>.
              </li>
              <li id="source-7">
                Yeh et al., 2022.{" "}
                <a href="https://doi.org/10.3390/s22020510">
                  Contribution of different subbands of ECG in sleep apnea detection
                </a>
                . Sensors.
              </li>
            </ol>
            <p>
              Full results, confidence intervals and changes made during the project are available on the{" "}
              <a href={REPO}>project page</a>. The model in the demonstration uses the same method as the one studied and was
              trained on all 35 training nights. The poor-signal example, b03, is one of those nights and is included
              only to demonstrate the warning.
            </p>
          </section>
        </main>
      </div>
    </>
  );
}

function Cite({ n }: { n: number }) {
  return (
    <a className="cite" href={`#source-${n}`} aria-label={`Source ${n}`}>
      {n}
    </a>
  );
}
