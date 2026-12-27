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
  ["problem", "The problem"],
  ["aim", "Our aim"],
  ["approach", "Our approach"],
  ["work", "What we did"],
  ["findings", "What we found"],
  ["try", "See it on a real night"],
  ["new", "What is new here"],
  ["healthcare", "How it could help"],
  ["limits", "What it can’t do"],
  ["next", "What comes next"],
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
            <h1>Finding sleep apnea in a single heartbeat recording</h1>
            <p className="byline">
              <strong>Meghna Ravikumar</strong>, 24BAI1134
            </p>
            <p className="abstract">
              People with sleep apnea stop breathing, again and again, while they sleep. Testing for it usually means a night
              wearing several sensors. We asked how much could be learned from just one: the ECG, a recording of the
              heartbeat that hospitals already use every day.
            </p>
            <NightFigure />
          </section>

          <section aria-label="Summary">
            <h2>In short</h2>
            <dl className="summary">
              <div>
                <dt>What we built</dt>
                <dd>
                  A very small computer model that reads a night of heartbeats and marks each minute that looks like apnea.
                  It runs on this page.
                </dd>
              </div>
              <div>
                <dt>What we found</dt>
                <dd>
                  Shown one apnea minute and one normal minute from the same night, it picks the right one about 88 times out
                  of 100. Guessing would get 50. On 35 further nights it got 91.
                </dd>
              </div>
              <div>
                <dt>What surprised us</dt>
                <dd>
                  How much the heartbeat rhythm gives away. One simple measurement, with no learning at all, gets 84 out of
                  100.
                </dd>
              </div>
              <div>
                <dt>What it is not</dt>
                <dd>
                  A medical test. It was studied on 70 nights from about 31 people, which is far too few to rely on for
                  anyone’s care.
                </dd>
              </div>
            </dl>
          </section>

          <section id="problem">
            <h2>The problem</h2>
            <p>
              In obstructive sleep apnea, the throat narrows or closes during sleep. Breathing becomes shallow or stops for
              ten seconds or more, oxygen drops, and the brain briefly wakes the body to breathe again. This can happen
              hundreds of times a night, and most people remember none of it. They only know that they wake up tired.
            </p>
            <p>
              It is very common. One study estimated that 936 million adults aged 30 to 69 have it worldwide, 425 million of
              them in a moderate or severe form.
              <Cite n={1} /> It also travels with heart disease: between 40% and 80% of people with conditions such as high
              blood pressure, heart failure or stroke have it, yet heart clinics often miss it.
              <Cite n={2} />
            </p>
            <p>
              The standard test is a night in a sleep laboratory, wired up to record brain waves, breathing, oxygen, movement
              and the heart. Simpler home tests exist and are recommended for many people, but they still need special
              equipment, a separate night and a specialist to read them.
              <Cite n={3} /> Someone first has to suspect apnea and ask for the test. A tired person who sleeps alone may
              never reach that point.
            </p>
          </section>

          <section id="aim">
            <h2>Our aim</h2>
            <p>
              We wanted to answer one question honestly:{" "}
              <strong>can a single heartbeat recording show, minute by minute, when a sleeping person has apnea?</strong>
            </p>
            <p>
              The word “honestly” matters. Computer models for health often look excellent in the study that introduces them
              and then disappoint on new people. So we had a second aim: to test the idea in a way that would expose a weak
              result instead of hiding it.
            </p>
          </section>

          <section id="approach">
            <h2>Our approach</h2>
            <p>
              The heart reacts to breathing. When breathing stops, the heart usually slows. When the person gasps and starts
              again, it speeds up. Over a run of apneas this makes a slow wave in the heart rate, a pattern doctors described
              in 1984.
              <Cite n={4} />
            </p>
            <BeatsFigure />
            <p>
              The same recording holds a second clue. As the chest rises and falls, the electrical signal reaching the sensor
              gets slightly stronger and weaker, so the height of each beat carries a faint trace of breathing.
            </p>
            <p>
              That gave us our approach. Instead of handing a computer the whole, very detailed ECG and hoping it would work
              out what matters, we first reduce the night to the two things we had reason to believe in:{" "}
              <strong>the time between heartbeats</strong> and <strong>the height of each beat</strong>. A small neural
              network, a program that learns patterns from examples, then looks at five minutes at a time and scores the one
              in the middle.
            </p>
          </section>

          <section id="work">
            <h2>What we did</h2>
            <h3>The recordings</h3>
            <p>
              We used the Apnea-ECG Database, a public collection made for exactly this question.
              <Cite n={5} /> We trained and tested on its 35 nights with published answers. Sleep experts had marked every
              minute as apnea or not, using breathing sensors our model never sees. That is 17,023 minutes, of which 6,511
              contain apnea.
            </p>
            <h3>Making the test fair</h3>
            <p>
              Some people were recorded on more than one night. If a model learns from one of a person’s nights and is tested
              on another, it can do well by recognizing the person. We found that this risk is real: a simple program could
              tell which of the 35 recordings a stretch of raw ECG came from 88% of the time, and even the heartbeats alone
              gave it away about half the time. So we matched recordings by age, sex, height and weight, sorted them into 24
              likely people, and always tested on people the model had not learned from.
            </p>
            <p>
              For the final study, we also wrote down what we expected, how we would measure it and what would count as
              success before training those models. That document is public and has not been changed since. Where we later
              strayed from it, the project page says so.
            </p>
            <h3>The attempts, including the failures</h3>
            <ol className="attempts">
              <li>
                <strong>First models.</strong> Our earliest networks did no better than guessing on new people. This round
                also tried training without pooling hospitals’ data in one place, which we have set aside for now.
              </li>
              <li>
                <strong>Networks on the full ECG.</strong> Larger networks given the raw signal did better than guessing, but
                lost to a short list of hand-made heartbeat measurements.
              </li>
              <li>
                <strong>A small network on heartbeats only.</strong> This is the approach described above, and the one that
                worked. It has about 2,100 adjustable numbers. Many modern networks have millions.
              </li>
            </ol>
          </section>

          <section id="findings">
            <h2>What we found</h2>
            <h3>Knowing where to look mattered more than a bigger model</h3>
            <p>
              We asked the same question of every method. Take one apnea minute and one normal minute from the same night:
              how often does the method rate the apnea minute higher? Always is 100. Guessing is 50.
            </p>
            <MethodsFigure />
            <p>
              The small heartbeat network came first. Adding the hand-made measurements to it did not help. The networks
              given the full ECG came last, probably because 35 nights are too few to discover from scratch what the other
              methods were told.
            </p>
            <p>
              The result to remember is the third row. Simply measuring how much the time between beats varies within a
              minute reaches 84. Our network is better, and the gap is larger than chance would easily explain, but it is a
              modest gain over a very simple idea. We added this comparison after seeing our results, because we wanted to
              know how much credit the network deserved.
            </p>

            <h3>The improvement held for everyone we could test</h3>
            <p>
              An average can hide people for whom a method fails, so we looked at each person separately. Compared with the
              hand-made measurements, the heartbeat network did better for all 15 people who had enough apnea to be scored
              this way. For some it was nearly perfect. For one it stayed poor.
            </p>
            <PeopleFigure />

            <h3>It can roughly tell a mild night from a severe one</h3>
            <p>
              Adding up the minutes gives an estimate for the whole night: how many minutes of each hour contain apnea. On
              average the estimate was off by 10 minutes per hour. Giving everyone the same average answer would be off by
              19.
            </p>
            <RatesFigure />
            <p>
              It leans towards the middle, though. For the 20 nights with clear apnea it came out about 8 minutes per hour
              too low, and for the 10 healthy nights about 8 too high. A healthy sleeper could look mildly affected, and a
              severe case milder than it is.
            </p>

            <h3>Rhythm did most of the work</h3>
            <p>We then took pieces away from the network, one at a time, to see what it had been relying on.</p>
            <ReliedOnTable />
            <p>
              The time between beats is what counts. Beat height, our second clue, added almost nothing. Seeing a few minutes
              around each moment helps, but nine minutes are no better than five. Learning from more people helped at first
              and had nearly levelled off by the end, although all of these people come from one small collection.
            </p>

            <h3>It held up on 35 more nights</h3>
            <p>
              The collection also has 35 nights that were set aside for testing. We scored them last, with the finished model
              and no further training, and wrote the rules for scoring before we looked. The one exception is the example
              night on this page, which we had already compared. Twelve of the nights come from seven people who, as far as
              we can tell, are not in our training nights. Those are the ones that count most.
            </p>
            <TestNightsTable />
            <p>
              For the new people it did better than we expected. That is encouraging, but only five of the seven had enough
              apnea for the main score, so a few different sleepers could change it noticeably. The simple measurement was
              close behind again.
            </p>
            <p>
              It also told every night with clear apnea among the new people apart from every healthy one. Two of the other
              nights went badly wrong, though: on one it caught only 41 of 200 apnea minutes, and on another it raised 187
              false alarms. The page’s signal warning would have appeared for both.
            </p>
            <p>
              These nights allow a comparison with others. Counting every minute, our model was right 86% of the time. The
              five best teams in the 2000 competition reached between 87% and 93% on the same nights.
              <Cite n={6} /> They could submit several times and see their score, and we scored once, but the honest reading
              is that our model is not the most accurate way to do this.
            </p>
          </section>

          <section id="try">
            <h2>See it on a real night</h2>
            <p>
              This is the working model, showing the night from the top of the page. Each strip is one hour, printed on ECG
              paper. Taller bars mean the model is more certain, and the dark line beneath marks the minutes the experts
              called apnea.
            </p>
            <ScreeningTool />
            <p>
              This person was not in our 35 training nights as far as age, sex, height and weight can tell. We chose the
              first test recording of which that was true, before comparing it with the experts. It caught 204 of 209 apnea
              minutes here and wrongly flagged 37 of 260 normal ones. <strong>Many nights go less well.</strong> Over all 35
              test nights it caught 80 of every 100 apnea minutes and wrongly flagged 10 of every 100 normal ones.
            </p>
          </section>

          <section id="new">
            <h2>What is new here</h2>
            <p>
              Finding apnea in an ECG is not a new idea. Teams in a public competition did it with this same collection in
              2000, and many papers have followed.
              <Cite n={6} /> We are not the first, and older methods have scored higher on the same nights. What this project
              adds is mostly in how carefully the question was asked:
            </p>
            <ul className="points">
              <li>
                <strong>People, not just minutes, were kept apart.</strong> Others have shown that mixing the same person
                into training and testing makes results on this collection look better than they are.
                <Cite n={7} /> We separated likely repeat visitors throughout.
              </li>
              <li>
                <strong>The rules came first.</strong> We fixed what would count as a win before training the final models.
              </li>
              <li>
                <strong>The network had to beat something simple.</strong> The one-number comparison shows how much of the
                result comes from learning, and how much from a rhythm doctors have known about for decades.
              </li>
              <li>
                <strong>Small enough to run anywhere.</strong> The model runs inside a web browser, so a recording can be
                read without being sent to anyone.
              </li>
              <li>
                <strong>It says when not to trust it.</strong> If the heartbeats can’t be followed reliably, the page warns
                you above the result.
              </li>
              <li>
                <strong>The failures are published too,</strong> along with the code and predictions, so others can check us.
              </li>
            </ul>
          </section>

          <section id="healthcare">
            <h2>How it could help</h2>
            <p>
              Nothing here is ready for patients. If larger studies confirmed the results, the most realistic role would be
              as an early hint: something that helps decide who should have a proper sleep test, never a replacement for one.
            </p>
            <h3>For heart doctors</h3>
            <p>
              Many heart patients already wear a small ECG recorder for a day and a night to look for rhythm problems. The
              same recording could be checked for signs of apnea without another night of testing. Apnea is common in these
              patients and often missed, and US heart specialists already recommend looking for it in people with
              hard-to-control blood pressure or an irregular heartbeat that keeps coming back.
              <Cite n={2} />
            </p>
            <h3>For sleep clinics</h3>
            <p>
              A rough ranking could help a clinic with a waiting list see the likely severe cases sooner. A minute-by-minute
              map also points a specialist to the parts of the night worth reading first, and lets them check the computer’s
              answer against the recording instead of accepting a single score.
            </p>
            <h3>For places without a sleep laboratory</h3>
            <p>
              A heart recorder is far simpler equipment than a sleep laboratory. A tool that needs one sensor, an ordinary
              computer and no internet connection while it works could offer a first check where today there is none.
            </p>
            <h3>For hospitals and device makers</h3>
            <p>
              Because the model is so small, it could plausibly run on a recorder or phone. Keeping recordings on the device
              is simpler for privacy than sending them away. The signal check matters just as much: a device that admits
              “this recording is too poor to read” is safer than one that always gives an answer.
            </p>
          </section>

          <section id="limits">
            <h2>What it can’t do</h2>
            <ul className="points">
              <li>
                <strong>It can’t diagnose or rule out apnea.</strong> It often misjudges single minutes, and healthy nights
                can look mildly affected.
              </li>
              <li>
                <strong>Its number is not the one doctors use.</strong> Clinics count breathing events per hour. We count
                minutes that contain any, which is a different measure.
              </li>
              <li>
                <strong>It has seen very few kinds of people.</strong> Of the 35 nights it learned from, 30 are from men, and
                ages run from 27 to 63. We don’t know how it does for most women, older people or children.
              </li>
              <li>
                <strong>Other causes can change the heart’s rhythm.</strong> We have not tested people with an irregular
                heartbeat, a pacemaker or medicines that slow the heart. These could hide the pattern or imitate it.
              </li>
              <li>
                <strong>It depends on a clean signal.</strong> Heartbeats were found poorly in 6 of the 35 recordings.
              </li>
              <li>
                <strong>It works after the night, not during it.</strong> Each minute is compared with the whole recording,
                so it can’t raise an alarm.
              </li>
            </ul>
          </section>

          <section id="next">
            <h2>What comes next</h2>
            <ol className="attempts">
              <li>
                <strong>Test on other hospitals’ recordings.</strong> This is the most important step. It needs hundreds of
                people, with more women, a wider range of ages and people who have heart conditions.
              </li>
              <li>
                <strong>Fix the lean towards the middle,</strong> so that healthy nights look healthy and severe nights look
                severe.
              </li>
              <li>
                <strong>Read poor signals better,</strong> especially from watches and patches, which are noisier than
                hospital recorders.
              </li>
              <li>
                <strong>Try a second everyday sensor.</strong> Blood oxygen, which many watches already estimate, falls
                directly because of apnea and may fill in what the heartbeat misses.
              </li>
              <li>
                <strong>Study it with doctors.</strong> The real question is not whether the scores are good, but whether
                seeing them leads to more people getting the right test. That needs a clinical trial and approval as a
                medical device.
              </li>
            </ol>
          </section>

          <section id="sources">
            <h2>Sources</h2>
            <ol className="sources">
              <li id="source-1">
                Benjafield and others, 2019.{" "}
                <a href="https://pubmed.ncbi.nlm.nih.gov/31300334/">
                  Estimation of the global prevalence and burden of obstructive sleep apnoea
                </a>
                . Lancet Respiratory Medicine. Funded by ResMed, which makes sleep apnea equipment.
              </li>
              <li id="source-2">
                Yeghiazarians and others, 2021.{" "}
                <a href="https://doi.org/10.1161/CIR.0000000000000988">Obstructive sleep apnea and cardiovascular disease</a>
                . A statement from the American Heart Association. Circulation.
              </li>
              <li id="source-3">
                Kapur and others, 2017.{" "}
                <a href="https://doi.org/10.5664/jcsm.6506">
                  Clinical practice guideline for diagnostic testing for adult obstructive sleep apnea
                </a>
                . Journal of Clinical Sleep Medicine.
              </li>
              <li id="source-4">
                Guilleminault and others, 1984.{" "}
                <a href="https://doi.org/10.1016/s0140-6736(84)90062-x">
                  Cyclical variation of the heart rate in sleep apnoea syndrome
                </a>
                . Lancet.
              </li>
              <li id="source-5">
                Penzel and others, 2000. <a href="https://physionet.org/content/apnea-ecg/1.0.0/">Apnea-ECG Database</a>,
                PhysioNet. Shared under the{" "}
                <a href="https://opendatacommons.org/licenses/by/1-0/">Open Data Commons Attribution License</a>.
              </li>
              <li id="source-6">
                PhysioNet and Computers in Cardiology, 2000.{" "}
                <a href="https://physionet.org/content/challenge-2000/1.0.0/">Challenge results</a>.
              </li>
              <li id="source-7">
                Yeh and others, 2022.{" "}
                <a href="https://doi.org/10.3390/s22020510">
                  Contribution of different subbands of ECG in sleep apnea detection
                </a>
                . Sensors.
              </li>
            </ol>
            <p>
              Every result, with its margin of error and the changes we made along the way, is on the{" "}
              <a href={REPO}>project page</a>. The model you can try here was built with the same recipe as the one studied,
              then trained on all 35 nights. The poor-signal example, b03, is one of those nights and is here only to show
              the warning.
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
